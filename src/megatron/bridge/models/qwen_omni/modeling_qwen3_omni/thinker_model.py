# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import deque
from dataclasses import dataclass

import torch
from megatron.core import InferenceParams, tensor_parallel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerConfig as Qwen3OmniMoeThinkerConfigHF,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder as Qwen3OmniMoeAudioEncoderHF,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeVisionEncoder as Qwen3OmniMoeVisionEncoderHF,
)

from megatron.bridge.models.qwen_omni.modeling_qwen3_omni.megatron_encoders import (
    Qwen3OmniAudioEncoder,
    Qwen3OmniVisionEncoder,
)
from megatron.bridge.models.qwen_omni.modeling_qwen3_omni.rope import (
    _get_feat_extract_output_lengths,
    get_rope_index,
)
from megatron.bridge.models.qwen_omni.modeling_qwen3_omni.transformer_config import (
    Qwen3OmniTransformerConfig,
)
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.text_model import Qwen3VLGPTModel
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
    split_data_cp_rank,
    split_deepstack_embs,
)
from megatron.bridge.utils.common_utils import hook_hf_module_setattr_for_tp_grad_sync


def _deep_getattr(module: torch.nn.Module, attr_path: str) -> torch.nn.Module:
    value = module
    for attr in attr_path.split("."):
        value = getattr(value, attr)
    return value


def _patch_get_input_embeddings(module: torch.nn.Module, attr_path: str) -> None:
    """Match ms-swift's tower patching for gradient-checkpoint input hooks."""

    def _get_input_embeddings(self) -> torch.nn.Module:
        return _deep_getattr(self, attr_path)

    module.get_input_embeddings = _get_input_embeddings.__get__(module, module.__class__)


def _build_text_only_mrope_position_ids(input_ids: torch.Tensor) -> torch.Tensor:
    """Create text-only multimodal rope ids shaped [3, batch, seq]."""
    batch_size, seq_len = input_ids.shape
    base = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
    base = base.unsqueeze(0).expand(batch_size, -1)
    return torch.stack([base, base, base], dim=0)


def _configure_multimodal_attn_impl(config: object, attn_impl: str | None) -> None:
    """Apply a requested attention implementation to HF multimodal configs."""
    if not attn_impl or attn_impl == "auto":
        return

    setattr(config, "_attn_implementation", attn_impl)
    setattr(config, "_attn_implementation_internal", attn_impl)
    setattr(config, "attn_implementation", attn_impl)

    use_flash_attn = attn_impl in {"flash_attn", "flash_attention_2"}
    setattr(config, "use_flash_attn", use_flash_attn)
    setattr(config, "_use_flash_attention_2", use_flash_attn)
    setattr(config, "_flash_attn_2_enabled", use_flash_attn)


def _enable_multimodal_gradient_checkpointing(module: torch.nn.Module) -> None:
    """Best-effort enable gradient checkpointing for HF multimodal towers."""
    if hasattr(module, "gradient_checkpointing_enable"):
        try:
            module.gradient_checkpointing_enable()
        except TypeError:
            module.gradient_checkpointing_enable({})
        except NotImplementedError:
            pass

    if hasattr(module, "enable_input_require_grads"):
        try:
            module.enable_input_require_grads()
        except AttributeError:
            pass
        except NotImplementedError:
            pass


def _trim_feature_sequence(
    features: torch.Tensor | None,
    multiscale_features: list[torch.Tensor] | None,
    expected_tokens: int,
    feature_name: str,
) -> tuple[torch.Tensor | None, list[torch.Tensor] | None]:
    if features is None:
        return None, multiscale_features

    produced_tokens = int(features.shape[0])
    if expected_tokens > produced_tokens:
        raise ValueError(
            f"{feature_name} placeholders exceed produced features: expected={expected_tokens}, produced={produced_tokens}"
        )
    if expected_tokens == produced_tokens:
        return features, multiscale_features

    trimmed_features = features[:expected_tokens]
    trimmed_multiscale = None
    if multiscale_features is not None:
        trimmed_multiscale = [feature[:expected_tokens] for feature in multiscale_features]
    return trimmed_features, trimmed_multiscale


def _audio_embeddings(outputs: object) -> torch.Tensor:
    """Audio tower output: a tensor (Megatron tower) or a Hugging Face output's ``last_hidden_state``."""
    return outputs if isinstance(outputs, torch.Tensor) else outputs.last_hidden_state


def _normalize_visual_outputs(outputs: object) -> tuple[torch.Tensor, list[torch.Tensor]]:
    def _as_feature_list(features: object) -> list[torch.Tensor]:
        if features is None:
            return []
        if isinstance(features, torch.Tensor):
            return [features]
        return list(features)

    if hasattr(outputs, "pooler_output") or hasattr(outputs, "last_hidden_state"):
        hidden_states = getattr(outputs, "pooler_output", None)
        if hidden_states is None:
            hidden_states = outputs.last_hidden_state
        deepstack_features = getattr(outputs, "deepstack_features", None)
        if deepstack_features is None:
            deepstack_features = getattr(outputs, "deepstack_feature_lists", None)
        if deepstack_features is None:
            deepstack_features = getattr(outputs, "hidden_states", None)
        return hidden_states, _as_feature_list(deepstack_features)

    if not isinstance(outputs, (tuple, list)) or len(outputs) == 0:
        raise TypeError(f"Unexpected vision encoder output type: {type(outputs)!r}")

    hidden_states = outputs[0]
    if len(outputs) == 2 and isinstance(outputs[1], (tuple, list)):
        deepstack_features = outputs[1]
    else:
        deepstack_features = outputs[1:]
    return hidden_states, _as_feature_list(deepstack_features)


@dataclass
class OmniEncoderFeatures:
    """Encoder outputs for one micro-batch, produced outside the language model.

    DistTrain encoder ranks and the multiplexing encoder replicas run the vision and audio
    towers; the decoder-only first stage consumes these features in place of its own towers.
    ``audio_embeds`` holds every produced audio token, before per-sample placeholder trimming.
    """

    vision_embeds: torch.Tensor | None
    deepstack_embeds: list[torch.Tensor]
    audio_embeds: torch.Tensor | None


def _image_chunk_bounds(grid_thw: torch.Tensor, num_chunks: int, index: int) -> tuple[int, int, int, int]:
    """Return (first image, end image, first patch row, end patch row) of one equal image chunk."""
    n_images = int(grid_thw.shape[0])
    if n_images % num_chunks:
        raise ValueError(f"{n_images} images per micro-batch cannot be split into {num_chunks} equal encoder shards")
    per_chunk = n_images // num_chunks
    rows = grid_thw.prod(dim=-1).tolist()
    start, end = index * per_chunk, (index + 1) * per_chunk
    return start, end, int(sum(rows[:start])), int(sum(rows[:end]))


def _audio_chunk_bounds(n_clips: int, num_chunks: int, index: int) -> tuple[int, int]:
    """Return the clip range of one equal audio chunk."""
    if n_clips % num_chunks:
        raise ValueError(
            f"{n_clips} audio clips per micro-batch cannot be split into {num_chunks} equal encoder shards"
        )
    per_chunk = n_clips // num_chunks
    return index * per_chunk, (index + 1) * per_chunk


def flatten_audio_features(
    input_features: torch.Tensor, feature_attention_mask: torch.Tensor | None, audio_feature_lengths: torch.Tensor
) -> torch.Tensor:
    """Concatenate the valid mel frames of every clip into the encoder's ``[mel, frames]`` input."""
    if feature_attention_mask is not None:
        return input_features.permute(0, 2, 1)[feature_attention_mask.bool()].permute(1, 0)
    if input_features.dim() == 2:
        return input_features
    frames = [
        clip[:, : int(length)] for clip, length in zip(input_features, audio_feature_lengths.tolist(), strict=True)
    ]
    return torch.cat(frames, dim=1)


class Qwen3OmniThinkerModel(MegatronModule):
    """Qwen3-Omni thinker model.

    The current implementation supports multimodal thinker-side forward paths
    for text, vision, and audio inputs.
    """

    def __init__(
        self,
        language_transformer_config: Qwen3OmniTransformerConfig,
        language_transformer_layer_spec: ModuleSpec,
        thinker_transformer_config: Qwen3OmniMoeThinkerConfigHF,
        parallel_output: bool = True,
        pre_process: bool = True,
        post_process: bool = True,
        add_encoder: bool = True,
        add_decoder: bool = True,
        pg_collection: ProcessGroupCollection | None = None,
    ) -> None:
        super().__init__(config=language_transformer_config)

        self.pre_process = pre_process
        self.post_process = post_process
        self.add_encoder = add_encoder
        self.add_decoder = add_decoder

        self.encoder_hidden_state = None
        self.visual = None
        self.audio_model = None
        self.language_model = None

        self.pg_collection = pg_collection
        self.image_token_id = language_transformer_config.image_token_id
        self.video_token_id = language_transformer_config.video_token_id
        self.audio_token_id = language_transformer_config.audio_token_id
        self.vision_start_token_id = language_transformer_config.vision_start_token_id
        self.audio_start_token_id = language_transformer_config.audio_start_token_id
        self.position_id_per_seconds = language_transformer_config.position_id_per_seconds
        self.seconds_per_chunk = language_transformer_config.seconds_per_chunk
        self.thinker_transformer_config = thinker_transformer_config

        dist_train = getattr(language_transformer_config, "dist_train", None)
        self.use_dist_train = bool(getattr(dist_train, "use_dist_train", False))
        self.has_vision_module = True
        self.has_audio_module = True
        if self.use_dist_train:
            if add_encoder == add_decoder:
                raise ValueError(
                    "Qwen3-Omni DistTrain places the encoders and the language model on disjoint ranks; "
                    f"got add_encoder={add_encoder}, add_decoder={add_decoder}"
                )
            self.vision_to_llm_dp_ratio = int(dist_train.vision_to_llm_dp_ratio)
            self.audio_to_llm_dp_ratio = int(
                getattr(dist_train, "audio_to_llm_dp_ratio", None) or dist_train.vision_to_llm_dp_ratio
            )
            self.has_vision_module = bool(getattr(dist_train, "has_vision_module", True))
            self.has_audio_module = bool(getattr(dist_train, "has_audio_module", True))
        # Features for the decoder-only first stage, one entry per micro-batch in schedule order.
        self.external_features: deque[OmniEncoderFeatures] = deque()
        self._dist_train_received: torch.Tensor | None = None
        self._dist_train_audio_received: torch.Tensor | None = None
        self._current_features: OmniEncoderFeatures | None = None
        self.n_deepstack = len(getattr(thinker_transformer_config.vision_config, "deepstack_visual_indexes", ()) or ())

        encoder_implementation = getattr(language_transformer_config, "encoder_implementation", "huggingface")
        if encoder_implementation not in ("huggingface", "megatron"):
            raise ValueError(f"unknown Qwen3-Omni encoder_implementation {encoder_implementation!r}")
        encoder_pipeline = not self.add_decoder and language_transformer_config.pipeline_model_parallel_size > 1
        build_vision = self.add_encoder and self.has_vision_module
        build_audio = self.add_encoder and self.has_audio_module
        if (build_vision or build_audio) and encoder_implementation == "megatron" and (
            self.pre_process or encoder_pipeline
        ):
            # Tensor-parallel towers over this model's TP group (language TP natively, the encoder TP
            # of DistTrain encoder ranks or the multiplexing encoder module).
            groups = pg_collection if pg_collection is not None else ProcessGroupCollection.use_mpu_process_groups()
            audio_groups = getattr(language_transformer_config, "audio_pg_collection", None) or groups
            if build_vision:
                self.visual = Qwen3OmniVisionEncoder(
                    thinker_transformer_config.vision_config, language_transformer_config, groups
                )
            if build_audio:
                self.audio_model = Qwen3OmniAudioEncoder(
                    thinker_transformer_config.audio_config, language_transformer_config, audio_groups
                )
            if getattr(language_transformer_config, "vit_gradient_checkpointing", False):
                raise ValueError(
                    "vit_gradient_checkpointing applies to the Hugging Face towers; use vision recompute settings"
                )
        elif self.pre_process and self.add_encoder:
            multimodal_attn_impl = getattr(language_transformer_config, "multimodal_attn_impl", "auto")
            if build_vision:
                _configure_multimodal_attn_impl(thinker_transformer_config.vision_config, multimodal_attn_impl)
                self.visual = Qwen3OmniMoeVisionEncoderHF._from_config(thinker_transformer_config.vision_config)
                hook_hf_module_setattr_for_tp_grad_sync(self.visual)
                _patch_get_input_embeddings(self.visual, "patch_embed")
                _configure_multimodal_attn_impl(
                    getattr(self.visual, "config", self.thinker_transformer_config.vision_config), multimodal_attn_impl
                )
                if getattr(language_transformer_config, "vit_gradient_checkpointing", False):
                    _enable_multimodal_gradient_checkpointing(self.visual)
            if build_audio:
                _configure_multimodal_attn_impl(thinker_transformer_config.audio_config, multimodal_attn_impl)
                self.audio_model = Qwen3OmniMoeAudioEncoderHF._from_config(thinker_transformer_config.audio_config)
                hook_hf_module_setattr_for_tp_grad_sync(self.audio_model)
                _patch_get_input_embeddings(self.audio_model, "conv_out")
                _configure_multimodal_attn_impl(
                    getattr(self.audio_model, "config", self.thinker_transformer_config.audio_config),
                    multimodal_attn_impl,
                )
                if getattr(language_transformer_config, "vit_gradient_checkpointing", False):
                    _enable_multimodal_gradient_checkpointing(self.audio_model)

        if not self.add_decoder:
            # Encoder-only replica (DistTrain encoder ranks, multiplexing encoder module).
            self.share_embeddings_and_output_weights = False
            return

        self.language_model = Qwen3VLGPTModel(
            config=language_transformer_config,
            transformer_layer_spec=language_transformer_layer_spec,
            vocab_size=language_transformer_config.vocab_size,
            max_sequence_length=language_transformer_config.language_max_sequence_length,
            parallel_output=parallel_output,
            position_embedding_type="mrope",
            rotary_percent=language_transformer_config.rotary_percent,
            pre_process=self.pre_process,
            post_process=self.post_process,
            rotary_base=language_transformer_config.rotary_base,
            fp16_lm_cross_entropy=language_transformer_config.fp16_lm_cross_entropy,
            logit_dtype=language_transformer_config.logit_dtype,
            share_embeddings_and_output_weights=language_transformer_config.share_embeddings_and_output_weights,
            scatter_embedding_sequence_parallel=False,
            pg_collection=pg_collection,
        )

        self.share_embeddings_and_output_weights = self.language_model.share_embeddings_and_output_weights

    def shared_embedding_or_output_weight(self):
        if self.add_decoder:
            return self.language_model.shared_embedding_or_output_weight()
        return None

    def set_input_tensor(self, input_tensor) -> None:
        if self.use_dist_train:
            if not isinstance(input_tensor, list) or len(input_tensor) != 1:
                raise ValueError(f"DistTrain expects a one-element input list, got {type(input_tensor)}")
            received = input_tensor[0]
            if received is None:
                return
            if not isinstance(received, dict):
                raise ValueError(f"DistTrain input must be a module-name dictionary, got {type(received)}")
            if "vision_module" in received:
                vision = received["vision_module"]
                self._dist_train_received = vision[0] if isinstance(vision, list) else vision
            if "audio_module" in received:
                audio = received["audio_module"]
                self._dist_train_audio_received = audio[0] if isinstance(audio, list) else audio
            if "language_module" in received:
                self.language_model.set_input_tensor(received["language_module"])
            return
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
        assert len(input_tensor) == 1, "input_tensor should only be length 1 for Qwen3Omni"

        if self.pre_process:
            self.encoder_hidden_state = input_tensor[0]
        else:
            self.language_model.set_input_tensor(input_tensor[0])

    def freeze(
        self,
        freeze_language_model: bool = False,
        freeze_vision_model: bool = False,
        freeze_audio_model: bool = False,
    ):
        modules = []
        if freeze_language_model and self.language_model is not None:
            modules.append(self.language_model)
        if freeze_vision_model and self.visual is not None:
            modules.append(self.visual)
        if freeze_audio_model and self.audio_model is not None:
            modules.append(self.audio_model)

        for module in modules:
            for param in module.parameters():
                param.requires_grad = False

    @staticmethod
    def _get_placeholder_mask(
        input_ids: torch.LongTensor,
        inputs_embeds: torch.FloatTensor,
        image_features: torch.FloatTensor | None = None,
        video_features: torch.FloatTensor | None = None,
        image_token_id: int = 151655,
        video_token_id: int = 151656,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_mask = input_ids == image_token_id
        video_mask = input_ids == video_token_id

        expanded_image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds)
        expanded_video_mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds)

        if image_features is not None and inputs_embeds[expanded_image_mask].numel() != image_features.numel():
            raise ValueError(
                f"Image features and image tokens do not match: tokens={image_mask.sum()}, "
                f"features={image_features.shape[0]}"
            )
        if video_features is not None and inputs_embeds[expanded_video_mask].numel() != video_features.numel():
            raise ValueError(
                f"Video features and video tokens do not match: tokens={video_mask.sum()}, "
                f"features={video_features.shape[0]}"
            )

        return image_mask, video_mask

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.visual is None:
            features = self._current_features
            if features is None or features.vision_embeds is None:
                raise RuntimeError("decoder-only Qwen3-Omni stage has no external image features for this micro-batch")
            return features.vision_embeds, list(features.deepstack_embeds)
        target_dtype = getattr(self.visual, "dtype", pixel_values.dtype)
        image_outputs = self.visual(pixel_values.to(dtype=target_dtype), grid_thw=image_grid_thw)
        return _normalize_visual_outputs(image_outputs)

    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.visual is None:
            raise NotImplementedError(
                "decoupled Qwen3-Omni encoders (DistTrain/multiplexing) support images, not video"
            )
        target_dtype = getattr(self.visual, "dtype", pixel_values_videos.dtype)
        video_outputs = self.visual(pixel_values_videos.to(dtype=target_dtype), grid_thw=video_grid_thw)
        return _normalize_visual_outputs(video_outputs)

    def get_audio_features(
        self,
        input_features: torch.FloatTensor,
        feature_attention_mask: torch.LongTensor | None = None,
        audio_feature_lengths: torch.LongTensor | None = None,
        expected_audio_token_counts: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            if self.audio_model is not None:
                # A decoder-only stage consumes delivered audio embeddings and needs only the lengths.
                input_features = input_features.permute(0, 2, 1)[feature_attention_mask.bool()].permute(1, 0)

        if audio_feature_lengths is None:
            raise ValueError("Either feature_attention_mask or audio_feature_lengths must be provided")

        if self.audio_model is None:
            features = self._current_features
            if features is None or features.audio_embeds is None:
                raise RuntimeError("decoder-only Qwen3-Omni stage has no external audio features for this micro-batch")
            audio_embeds = features.audio_embeds
            n_window = getattr(self.thinker_transformer_config.audio_config, "n_window", 50)
        else:
            target_dtype = getattr(self.audio_model, "dtype", input_features.dtype)
            audio_outputs = self.audio_model(
                input_features.to(dtype=target_dtype),
                feature_lens=audio_feature_lengths,
            )
            audio_embeds = _audio_embeddings(audio_outputs)
            n_window = getattr(self.thinker_transformer_config.audio_config, "n_window", 50)

        if expected_audio_token_counts is None:
            return audio_embeds

        produced_output_lengths = _get_feat_extract_output_lengths(audio_feature_lengths, n_window)
        expected_audio_token_counts = expected_audio_token_counts.to(produced_output_lengths.device)
        if produced_output_lengths.numel() != expected_audio_token_counts.numel():
            # Several clips per sample: per-clip trimming is ambiguous, so require exact placeholder counts.
            if int(produced_output_lengths.sum()) != int(expected_audio_token_counts.sum()):
                raise ValueError(
                    "Audio placeholders do not match produced audio tokens with several clips per sample: "
                    f"expected={int(expected_audio_token_counts.sum())}, produced={int(produced_output_lengths.sum())}"
                )
            return audio_embeds

        trimmed_embeds = []
        start = 0
        for produced_len, expected_len in zip(
            produced_output_lengths.tolist(), expected_audio_token_counts.tolist(), strict=True
        ):
            end = start + int(produced_len)
            if expected_len > produced_len:
                raise ValueError(
                    f"Audio token placeholders exceed produced audio features: expected={expected_len}, produced={produced_len}"
                )
            trimmed_embeds.append(audio_embeds[start : start + int(expected_len)])
            start = end

        return (
            torch.cat(trimmed_embeds, dim=0) if trimmed_embeds else audio_embeds.new_zeros((0, audio_embeds.shape[-1]))
        )

    def encode_multimodal(
        self,
        *,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        audio_features: torch.Tensor | None,
        audio_feature_lengths: torch.Tensor | None,
    ) -> OmniEncoderFeatures:
        """Run the vision and audio towers on already sharded inputs.

        ``audio_features`` is the flattened ``[mel, frames]`` encoder input (see
        :func:`flatten_audio_features`). Used by encoder-only replicas.
        """
        vision_embeds, deepstack = None, []
        if pixel_values is not None and pixel_values.shape[0] > 0:
            vision_embeds, deepstack = self.get_image_features(pixel_values, image_grid_thw)
        audio_embeds = None
        if audio_features is not None and audio_feature_lengths is not None and audio_feature_lengths.numel() > 0:
            target_dtype = getattr(self.audio_model, "dtype", audio_features.dtype)
            audio_embeds = _audio_embeddings(
                self.audio_model(audio_features.to(dtype=target_dtype), feature_lens=audio_feature_lengths)
            )
        return OmniEncoderFeatures(vision_embeds, deepstack, audio_embeds)

    def _dist_train_encode(
        self,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        input_features: torch.Tensor | None,
        feature_attention_mask: torch.Tensor | None,
        audio_feature_lengths: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Encode this encoder rank's equal shard of the language micro-batch and pack it."""
        split_towers = self.visual is None or self.audio_model is None
        vision_ratio = self.vision_to_llm_dp_ratio
        audio_ratio = getattr(self, "audio_to_llm_dp_ratio", vision_ratio)
        shard_pixels = shard_grid = None
        if pixel_values is not None and self.visual is not None:
            index = self.pg_collection.dp.rank() % vision_ratio
            first, end, row_start, row_end = _image_chunk_bounds(image_grid_thw, vision_ratio, index)
            shard_pixels, shard_grid = pixel_values[row_start:row_end], image_grid_thw[first:end]
        shard_audio = shard_lengths = None
        if input_features is not None and self.audio_model is not None:
            lengths = audio_feature_lengths
            if lengths is None:
                lengths = feature_attention_mask.sum(dim=1)
            index = self.pg_collection.dp.rank() % audio_ratio
            first, end = _audio_chunk_bounds(int(lengths.numel()), audio_ratio, index)
            mask = feature_attention_mask[first:end] if feature_attention_mask is not None else None
            shard_lengths = lengths[first:end]
            shard_audio = flatten_audio_features(input_features[first:end], mask, shard_lengths)
        if self.pg_collection.pp.size() > 1:
            received = self._dist_train_received
            received_audio = self._dist_train_audio_received
            self._dist_train_received = self._dist_train_audio_received = None
            if not split_towers and received is not None:
                # Shared vision/audio ranks send one intra-encoder payload under vision_module.
                payload = received.reshape(-1)
                vision_values = self.visual.inter_stage_input_size(shard_grid)
                received, received_audio = payload[:vision_values], payload[vision_values:]
            vision, deepstack = None, ()
            if self.visual is not None:
                vision, deepstack = self.visual.run_dist_train_stage(shard_pixels, shard_grid, received)
            audio = None
            if self.audio_model is not None:
                audio = self.audio_model.run_dist_train_stage(shard_audio, shard_lengths, received_audio)
            if self.pg_collection.pp.rank() < self.pg_collection.pp.size() - 1:
                if self.visual is None:
                    return {"audio_module": audio}
                packed_vision = self.visual.pack_inter_stage(vision, deepstack)
                if audio is not None:
                    packed_vision = torch.cat((packed_vision, audio.reshape(1, -1)), dim=1)
                return {"vision_module": packed_vision}
            features = OmniEncoderFeatures(vision, list(deepstack), audio)
        else:
            features = self.encode_multimodal(
                pixel_values=shard_pixels,
                image_grid_thw=shard_grid,
                audio_features=shard_audio,
                audio_feature_lengths=shard_lengths,
            )
        if split_towers:
            if self.visual is not None:
                if features.vision_embeds is None:
                    raise ValueError("DistTrain vision ranks require image inputs")
                parts = [features.vision_embeds, *features.deepstack_embeds]
                return {"vision_module": torch.cat(parts, dim=0).unsqueeze(0)}
            if features.audio_embeds is None:
                raise ValueError("DistTrain audio ranks require audio inputs")
            return {"audio_module": features.audio_embeds.unsqueeze(0)}
        parts = []
        if features.vision_embeds is not None:
            parts.extend([features.vision_embeds, *features.deepstack_embeds])
        if features.audio_embeds is not None:
            parts.append(features.audio_embeds)
        if not parts:
            raise ValueError("DistTrain Qwen3-Omni encoder ranks require image or audio inputs")
        # The multi-module communicator moves 3D [batch, rows, hidden] tensors; fan-in stacks shards on dim 0.
        return {"vision_module": torch.cat(parts, dim=0).unsqueeze(0)}

    def _dist_train_unpack(
        self, image_grid_thw: torch.Tensor | None, audio_feature_lengths: torch.Tensor | None
    ) -> OmniEncoderFeatures:
        """Split the encoder ranks' packed shards back into vision, DeepStack and audio features."""
        received = self._dist_train_received
        audio_received = self._dist_train_audio_received
        self._dist_train_received = None
        self._dist_train_audio_received = None
        if received is None and audio_received is None:
            raise RuntimeError("DistTrain language stage did not receive encoder features for this micro-batch")
        vision_ratio = self.vision_to_llm_dp_ratio
        audio_ratio = getattr(self, "audio_to_llm_dp_ratio", vision_ratio)
        merge = self.config.spatial_merge_size**2
        n_window = getattr(self.thinker_transformer_config.audio_config, "n_window", 50)
        vision, deepstack, audio = [], [[] for _ in range(self.n_deepstack)], []
        if audio_received is None:
            hidden = received.shape[-1]
            shards = received.reshape(vision_ratio, -1, hidden)
            for index in range(vision_ratio):
                vision_rows = 0
                if image_grid_thw is not None:
                    first, end, _, _ = _image_chunk_bounds(image_grid_thw, vision_ratio, index)
                    vision_rows = int(image_grid_thw[first:end].prod(dim=-1).sum()) // merge
                audio_rows = 0
                if audio_feature_lengths is not None:
                    first, end = _audio_chunk_bounds(int(audio_feature_lengths.numel()), vision_ratio, index)
                    audio_rows = int(_get_feat_extract_output_lengths(audio_feature_lengths[first:end], n_window).sum())
                vision_block = vision_rows * (1 + self.n_deepstack) if vision_rows else 0
                if shards.shape[1] != vision_block + audio_rows:
                    raise ValueError(
                        f"DistTrain encoder shard {index} has {shards.shape[1]} rows, "
                        f"expected {vision_block + audio_rows}"
                    )
                shard = shards[index]
                if vision_rows:
                    vision.append(shard[:vision_rows])
                    for k in range(self.n_deepstack):
                        deepstack[k].append(shard[vision_rows * (1 + k) : vision_rows * (2 + k)])
                if audio_rows:
                    audio.append(shard[vision_block:])
        else:
            if received is not None:
                hidden = received.shape[-1]
                shards = received.reshape(vision_ratio, -1, hidden)
                for index in range(vision_ratio):
                    vision_rows = 0
                    if image_grid_thw is not None:
                        first, end, _, _ = _image_chunk_bounds(image_grid_thw, vision_ratio, index)
                        vision_rows = int(image_grid_thw[first:end].prod(dim=-1).sum()) // merge
                    vision_block = vision_rows * (1 + self.n_deepstack) if vision_rows else 0
                    if shards.shape[1] != vision_block:
                        raise ValueError(
                            f"DistTrain vision shard {index} has {shards.shape[1]} rows, expected {vision_block}"
                        )
                    if vision_rows:
                        shard = shards[index]
                        vision.append(shard[:vision_rows])
                        for k in range(self.n_deepstack):
                            deepstack[k].append(shard[vision_rows * (1 + k) : vision_rows * (2 + k)])
            hidden = audio_received.shape[-1]
            shards = audio_received.reshape(audio_ratio, -1, hidden)
            for index in range(audio_ratio):
                audio_rows = 0
                if audio_feature_lengths is not None:
                    first, end = _audio_chunk_bounds(int(audio_feature_lengths.numel()), audio_ratio, index)
                    audio_rows = int(_get_feat_extract_output_lengths(audio_feature_lengths[first:end], n_window).sum())
                if shards.shape[1] != audio_rows:
                    raise ValueError(
                        f"DistTrain audio shard {index} has {shards.shape[1]} rows, expected {audio_rows}"
                    )
                if audio_rows:
                    audio.append(shards[index])
        return OmniEncoderFeatures(
            torch.cat(vision) if vision else None,
            [torch.cat(parts) for parts in deepstack] if vision else [],
            torch.cat(audio) if audio else None,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        inference_params: InferenceParams | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        extra_block_kwargs: dict | None = None,
        runtime_gather_output: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        video_second_per_grid: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        audio_feature_lengths: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if inference_params is not None:
            raise NotImplementedError("Qwen3-Omni Megatron inference is not implemented yet.")
        if packed_seq_params is not None:
            raise NotImplementedError("Qwen3-Omni packed sequence support is not implemented yet.")

        cp_size = self.pg_collection.cp.size() if self.pg_collection is not None else 1
        cp_rank = self.pg_collection.cp.rank() if self.pg_collection is not None else 0
        tp_size = self.pg_collection.tp.size() if self.pg_collection is not None else 1
        tp_rank = self.pg_collection.tp.rank() if self.pg_collection is not None else 0

        if audio_feature_lengths is None and feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)

        if self.language_model is None:
            if not self.use_dist_train:
                raise RuntimeError("an encoder-only Qwen3-Omni replica is driven through encode_multimodal()")
            return self._dist_train_encode(
                pixel_values, image_grid_thw, input_features, feature_attention_mask, audio_feature_lengths
            )
        if self.pre_process and self.visual is None:
            if self.use_dist_train:
                self._current_features = self._dist_train_unpack(image_grid_thw, audio_feature_lengths)
            elif self.external_features:
                self._current_features = self.external_features.popleft()
            else:
                raise RuntimeError("decoder-only Qwen3-Omni first stage has no queued encoder features")

        if position_ids is None:
            has_multimodal_inputs = any(
                value is not None
                for value in (pixel_values, pixel_values_videos, input_features, audio_feature_lengths)
            )
            if not has_multimodal_inputs:
                position_ids = _build_text_only_mrope_position_ids(input_ids)
            else:
                rope_attention_mask = None if cp_size > 1 and packed_seq_params is None else attention_mask
                position_ids, _ = get_rope_index(
                    self.config.spatial_merge_size,
                    self.image_token_id,
                    self.video_token_id,
                    self.audio_token_id,
                    self.vision_start_token_id,
                    self.audio_start_token_id,
                    self.position_id_per_seconds,
                    input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    second_per_grids=video_second_per_grid,
                    attention_mask=rope_attention_mask,
                    audio_seqlens=audio_feature_lengths,
                )

        if self.pre_process:
            combined_embeddings = self.language_model.embedding(
                input_ids=input_ids,
                position_ids=None,
            ).clone()

            visual_pos_masks = None
            deepstack_visual_embeds = None

            if pixel_values is not None or pixel_values_videos is not None:
                inputs_embeds_bsh = combined_embeddings.transpose(0, 1).contiguous()

                image_embeds = None
                image_embeds_multiscale = None
                if pixel_values is not None:
                    if image_grid_thw is None:
                        raise ValueError("image_grid_thw is required when pixel_values is provided")
                    image_embeds, image_embeds_multiscale = self.get_image_features(pixel_values, image_grid_thw)
                    image_embeds = image_embeds.to(inputs_embeds_bsh.device, inputs_embeds_bsh.dtype)
                    image_embeds_multiscale = [
                        embed.to(inputs_embeds_bsh.device, inputs_embeds_bsh.dtype)
                        for embed in image_embeds_multiscale
                    ]
                    image_embeds, image_embeds_multiscale = _trim_feature_sequence(
                        image_embeds,
                        image_embeds_multiscale,
                        expected_tokens=int((input_ids == self.image_token_id).sum().item()),
                        feature_name="Image features",
                    )

                video_embeds = None
                video_embeds_multiscale = None
                if pixel_values_videos is not None:
                    if video_grid_thw is None:
                        raise ValueError("video_grid_thw is required when pixel_values_videos is provided")
                    video_embeds, video_embeds_multiscale = self.get_video_features(
                        pixel_values_videos, video_grid_thw
                    )
                    video_embeds = video_embeds.to(inputs_embeds_bsh.device, inputs_embeds_bsh.dtype)
                    video_embeds_multiscale = [
                        embed.to(inputs_embeds_bsh.device, inputs_embeds_bsh.dtype)
                        for embed in video_embeds_multiscale
                    ]
                    video_embeds, video_embeds_multiscale = _trim_feature_sequence(
                        video_embeds,
                        video_embeds_multiscale,
                        expected_tokens=int((input_ids == self.video_token_id).sum().item()),
                        feature_name="Video features",
                    )

                image_mask, video_mask = self._get_placeholder_mask(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds_bsh,
                    image_features=image_embeds,
                    video_features=video_embeds,
                    image_token_id=self.image_token_id,
                    video_token_id=self.video_token_id,
                )

                if image_embeds is not None:
                    inputs_embeds_bsh.masked_scatter_(
                        image_mask.unsqueeze(-1).expand_as(inputs_embeds_bsh), image_embeds
                    )
                    visual_pos_masks = image_mask
                    deepstack_visual_embeds = image_embeds_multiscale

                if video_embeds is not None:
                    inputs_embeds_bsh.masked_scatter_(
                        video_mask.unsqueeze(-1).expand_as(inputs_embeds_bsh), video_embeds
                    )
                    if deepstack_visual_embeds is None:
                        visual_pos_masks = video_mask
                        deepstack_visual_embeds = video_embeds_multiscale
                    else:
                        assert visual_pos_masks is not None
                        visual_pos_masks = visual_pos_masks | video_mask
                        joint_embeds: list[torch.Tensor] = []
                        image_mask_joint = image_mask[visual_pos_masks]
                        video_mask_joint = video_mask[visual_pos_masks]
                        for image_embed, video_embed in zip(
                            deepstack_visual_embeds, video_embeds_multiscale, strict=True
                        ):
                            embed_joint = image_embed.new_zeros(
                                (int(visual_pos_masks.sum().item()), image_embed.shape[-1])
                            )
                            embed_joint[image_mask_joint] = image_embed
                            embed_joint[video_mask_joint] = video_embed
                            joint_embeds.append(embed_joint)
                        deepstack_visual_embeds = joint_embeds

                combined_embeddings = inputs_embeds_bsh.transpose(0, 1).contiguous()
            else:
                visual_pos_masks = None
                deepstack_visual_embeds = None

            if input_features is not None:
                expected_audio_token_counts = (input_ids == self.audio_token_id).sum(dim=1)
                audio_embeds = self.get_audio_features(
                    input_features,
                    feature_attention_mask=feature_attention_mask,
                    audio_feature_lengths=audio_feature_lengths,
                    expected_audio_token_counts=expected_audio_token_counts,
                )
                audio_embeds = audio_embeds.to(combined_embeddings.device, combined_embeddings.dtype)
                combined_embeddings_bsh = combined_embeddings.transpose(0, 1).contiguous()
                audio_mask = input_ids == self.audio_token_id
                if combined_embeddings_bsh[audio_mask].numel() != audio_embeds.numel():
                    raise ValueError(
                        f"Audio features and audio tokens do not match: tokens={audio_mask.sum()}, "
                        f"features={audio_embeds.shape[0]}"
                    )
                combined_embeddings_bsh.masked_scatter_(
                    audio_mask.unsqueeze(-1).expand_as(combined_embeddings_bsh),
                    audio_embeds,
                )
                combined_embeddings = combined_embeddings_bsh.transpose(0, 1).contiguous()

            if combined_embeddings is not None and cp_size > 1 and packed_seq_params is None:
                combined_embeddings = split_data_cp_rank(combined_embeddings, cp_size, 0, cp_rank)

            sp_pad_len = 0
            if self.config.sequence_parallel:
                seq_len = combined_embeddings.shape[0]
                sp_pad_len = (tp_size - seq_len % tp_size) % tp_size
                if sp_pad_len > 0:
                    combined_embeddings = torch.nn.functional.pad(combined_embeddings, (0, 0, 0, 0, 0, sp_pad_len))
                    if visual_pos_masks is not None:
                        visual_pos_masks = torch.nn.functional.pad(visual_pos_masks, (0, sp_pad_len), value=False)
                combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(
                    combined_embeddings, group=self.pg_collection.tp
                )
                combined_embeddings = combined_embeddings.contiguous()
        else:
            combined_embeddings = None
            visual_pos_masks = None
            deepstack_visual_embeds = None
            sp_pad_len = 0

        if sp_pad_len > 0 and position_ids is not None:
            position_ids = torch.nn.functional.pad(position_ids, (0, sp_pad_len), mode="replicate")

        if self.config.sequence_parallel or cp_size > 1:
            visual_pos_masks, deepstack_visual_embeds = split_deepstack_embs(
                visual_pos_masks,
                deepstack_visual_embeds,
                tp_size=tp_size,
                tp_rank=tp_rank,
                cp_size=cp_size,
                cp_rank=cp_rank,
                sequence_parallel=self.config.sequence_parallel,
            )

        self._current_features = None
        output = self.language_model(
            input_ids=None if combined_embeddings is not None else input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=combined_embeddings,
            labels=labels,
            inference_params=inference_params,
            packed_seq_params=packed_seq_params,
            runtime_gather_output=runtime_gather_output,
            extra_block_kwargs=extra_block_kwargs,
            loss_mask=loss_mask,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
        if self.use_dist_train and not self.post_process:
            return {"language_module": output}
        return output
