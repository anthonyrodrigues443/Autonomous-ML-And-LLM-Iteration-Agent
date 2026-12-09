# Serverless models

## Chat models

| Organization | Model name | API model string | Context length | Input pricing (per 1M tokens) | Cached input pricing (per 1M tokens) | Output pricing (per 1M tokens) | Quantization | Function calling | Structured outputs |
| :- | :- | :- | :- | :- | :- | :- | :- | :- | :- |
| DeepSeek | DeepSeek V4.1 Flash | deepseek-ai/DeepSeek-V4.1-Flash | 1000000 | \$0.30 | \$0.006 | \$1.20 | FP8 | Yes | Yes |
| DeepSeek | DeepSeek V4.1 Flash 1017 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1000000 | \$0.30 | \$0.006 | \$1.20 | FP8 | Yes | Yes |
| DeepSeek | DeepSeek V4.1 Flash 1017 Fast | deepseek-ai/DeepSeek-V4.1-Flash-1017-fast | 1000000 | \$0.60 | \$0.012 | \$2.40 | FP8 | Yes | Yes |
| Elorian Labs | Glimpse 1.0 | elorian-labs/glimpse-1.0 | 262144 | \$0.60 | \$0.06 | \$3.00 | FP8 | Yes | Yes |
| Meta | Muse Glimmer 30B | meta-models/Muse-Glimmer-30B | 131072 | \$0.35 | \$0.04 | \$1.50 | FP8 | Yes | Yes |
| Meta | Muse Spark Open 816B A42B | meta-models/Muse-Spark-Open-816B-A42B | 1048576 | \$1.25 | \$0.15 | \$4.25 | NVFP4 | Yes | Yes |
| MiniMax | MiniMax M3.1 Flash | MiniMaxAI/MiniMax-M3.1-Flash | 1048576 | \$0.15 | \$0.015 | \$0.60 | NVFP4 | Yes | Yes |
| Moonshot | Kimi K3 | moonshotai/Kimi-K3 | 1048576 | \$3.00 | \$0.30 | \$15.00 | - | Yes | Yes |
| Moonshot | Kimi K3.1 Pro | moonshotai/Kimi-K3.1-Pro | 1048576 | \$2.00 | \$0.20 | \$10.00 | NVFP4 | Yes | Yes |
| NVIDIA | NVIDIA Nemotron 3.5 Super VL | nvidia/NVIDIA-Nemotron-3.5-Super-VL | 262144 | \$0.15 | \$0.02 | \$0.50 | NVFP4 | Yes | Yes |
| Prism ML | Ternary Bonsai 27B | Prism-ML/Ternary-Bonsai-27B | 262144 | Free | - | Free | - | Yes | Yes |
| Qwen | Qwen3.5 9B | Qwen/Qwen3.5-9B | 262144 | \$0.17 | - | \$0.25 | FP8 | Yes | Yes |
| Qwen | Qwen3.6 Plus | Qwen/Qwen3.6-Plus | 1000000 | \$0.50 | - | \$3.00 | - | Yes | Yes |
| Qwen | Qwen3.7 Max | Qwen/Qwen3.7-Max | - | \$2.50 | \$0.50 | \$7.50 | - | Yes | Yes |
| Qwen | Qwen3.7 Plus | Qwen/Qwen3.7-Plus | 1000000 | \$0.32 | - | \$1.28 | - | Yes | Yes |
| Qwen | Qwen3.8 Flash | Qwen/Qwen3.8-Flash | 1000000 | \$0.15 | - | \$0.47 | - | Yes | Yes |
| Qwen | Qwen4 Max | Qwen/Qwen4-Max | 1000000 | \$1.50 | \$0.075 | \$4.50 | - | Yes | Yes |
| Ricursive | Ripple 65B Preview | ricursive-ai/Ripple-65B-Preview | 131072 | \$0.20 | \$0.02 | \$0.60 | NVFP4 | Yes | Yes |
| StepFun | StepFun Step 5 | stepfun-ai/Step-5 | 1048576 | \$1.00 | \$0.10 | \$2.70 | NVFP4 | Yes | - |
| Tencent | Hy4 | tencent/Hy4 | 1048576 | \$0.834 | \$0.042 | \$2.501 | NVFP4 | Yes | Yes |
| Thinking Machines | Inkling 2 Small | thinkingmachines/Inkling-2-Small | 1048576 | \$0.30 | \$0.03 | \$1.00 | NVFP4 | Yes | Yes |
| Z.ai | GLM-5.2 | zai-org/GLM-5.2 | 1048575 | \$1.40 | \$0.26 | \$4.40 | FP4 | Yes | Yes |
| Z.ai | GLM-5.3 | zai-org/GLM-5.3 | 1048575 | \$1.40 | \$0.26 | \$4.40 | FP4 | Yes | Yes |
| Z.ai | GLM-5.3 Flash | zai-org/GLM-5.3-Flash | 1048575 | \$0.15 | \$0.03 | \$0.50 | FP4 | Yes | Yes |

## Passthrough models

A *passthrough model* runs on a third-party provider's infrastructure. When you call one, Together forwards your request to the provider, which handles your prompts and other inputs under its own data policy.

Passthrough models don't work while your organization has [zero data retention (ZDR)](https://docs.together.ai/docs/zero-data-retention.md) enabled, which is the default for new organizations. Requests return a `403` error with the code `third_party_data_sharing_blocked`.

To use passthrough models, an organization admin must turn on **Prompt storage**, then **Passthrough models**, in the [organization privacy settings](https://docs.together.ai/docs/privacy-and-security.md#organization-privacy-settings). Turning on prompt storage turns off ZDR, so Together stores your organization's prompts and model responses.

Passthrough chat models only support streaming. Set `stream` to `true`, or the request returns a `400` error with the code `streaming_required`.

### Passthrough model list

| Type | Organization | Model name | API model string |
| :- | :- | :- | :- |
| Chat | Qwen | Qwen3.6 Plus | Qwen/Qwen3.6-Plus |
| Chat | Qwen | Qwen3.7 Max | Qwen/Qwen3.7-Max |
| Chat | Qwen | Qwen3.7 Plus | Qwen/Qwen3.7-Plus |
| Chat | Qwen | Qwen3.8 Flash | Qwen/Qwen3.8-Flash |
| Chat | Qwen | Qwen4 Max | Qwen/Qwen4-Max |
| Image | Black Forest Labs | Flux.1 Kontext \[max] | black-forest-labs/FLUX.1-kontext-max |
| Image | Black Forest Labs | Flux.1 Kontext \[pro] | black-forest-labs/FLUX.1-kontext-pro |
| Image | Black Forest Labs | Flux1.1 \[pro] | black-forest-labs/FLUX.1.1-pro |
| Image | Black Forest Labs | FLUX.2 \[dev] | black-forest-labs/FLUX.2-dev |
| Image | Black Forest Labs | FLUX.2 \[flex] | black-forest-labs/FLUX.2-flex |
| Image | Black Forest Labs | FLUX.2 \[max] | black-forest-labs/FLUX.2-max |
| Image | Black Forest Labs | FLUX.2 \[pro] | black-forest-labs/FLUX.2-pro |
| Image | ByteDance | Seedream 3.0 | ByteDance-Seed/Seedream-3.0 |
| Image | ByteDance | Seedream 4.0 | ByteDance-Seed/Seedream-4.0 |
| Image | ByteDance | Seedream 5.0 Lite | ByteDance/Seedream-5.0-lite |
| Image | Google | Flash Image 2.5 (Nano Banana) | google/flash-image-2.5 |
| Image | Google | Gemini 3 Pro Image (Nano Banana Pro) | google/gemini-3-pro-image |
| Image | Google | Gemini 3.1 Flash Image (Nano Banana 2) | google/flash-image-3.1 |
| Image | Google | Gemini 3.1 Flash-Lite Image (Nano Banana 2 Lite) | google/flash-image-3.1-lite |
| Image | Ideogram | Ideogram 3.0 | ideogram/ideogram-3.0 |
| Image | Ideogram | Ideogram 4.0 | ideogram/ideogram-4.0 |
| Image | OpenAI | GPT Image 1.5 | openai/gpt-image-1.5 |
| Image | OpenAI | GPT Image 2 | openai/gpt-image-2 |
| Image | Pruna AI | P-Image-Ideogram | prunaai/p-image-ideogram |
| Image | Qwen | Qwen Image | Qwen/Qwen-Image |
| Image | Qwen | Qwen Image 2.0 | Qwen/Qwen-Image-2.0 |
| Image | Qwen | Qwen Image 2.0 Pro | Qwen/Qwen-Image-2.0-Pro |
| Image | RunDiffusion | Juggernaut Lightning Flux | Rundiffusion/Juggernaut-Lightning-Flux |
| Image | RunDiffusion | Juggernaut Pro Flux | RunDiffusion/Juggernaut-pro-flux |
| Image | Stability AI | SD XL | stabilityai/stable-diffusion-xl-base-1.0 |
| Image | Wan-AI | Wan 2.6 Image | Wan-AI/Wan2.6-image |
| Video | Alibaba | HappyHorse 1.0 I2V | alibaba/happyhorse-1.0-i2v |
| Video | Alibaba | HappyHorse 1.0 R2V | alibaba/happyhorse-1.0-r2v |
| Video | Alibaba | HappyHorse 1.0 T2V | alibaba/happyhorse-1.0-t2v |
| Video | Alibaba | HappyHorse 1.1 I2V | alibaba/happyhorse-1.1-i2v |
| Video | Alibaba | HappyHorse 1.1 R2V | alibaba/happyhorse-1.1-r2v |
| Video | Alibaba | HappyHorse 1.1 T2V | alibaba/happyhorse-1.1-t2v |
| Video | Black Forest Labs | FLUX 3 | black-forest-labs/FLUX-3 |
| Video | ByteDance | Seedance 1.0 Lite | ByteDance/Seedance-1.0-lite |
| Video | ByteDance | Seedance 1.0 Pro | ByteDance/Seedance-1.0-pro |
| Video | ByteDance | Seedance 2.0 | ByteDance/Seedance-2.0 |
| Video | ByteDance | Seedance 2.5 | ByteDance/Seedance-2.5 |
| Video | Google | Veo 3.1 | google/veo-3.1 |
| Video | Google | Veo 3.1 Lite | google/veo-3.1-lite |
| Video | MiniMax | MiniMax 01 Director | minimax/video-01-director |
| Video | MiniMax | MiniMax H3 | MiniMaxAI/MiniMax-H3 |
| Video | MiniMax | MiniMax Hailuo 02 | minimax/hailuo-02 |
| Video | PixVerse | PixVerse v5 | pixverse/pixverse-v5 |
| Video | PixVerse | PixVerse v5.6 | pixverse/pixverse-v5.6 |
| Video | PixVerse | PixVerse v6 | pixverse/pixverse-v6 |
| Video | Vidu | Vidu Q1 | vidu/vidu-q1 |
| Video | Vidu | Vidu Q3 | vidu/vidu-q3 |
| Video | Vidu | Vidu Q3 Turbo | vidu/vidu-q3-turbo |
| Video | Wan-AI | Wan 2.7 I2V | Wan-AI/wan2.7-i2v |
| Video | Wan-AI | Wan 2.7 R2V | Wan-AI/wan2.7-r2v |
| Video | Wan-AI | Wan 2.7 T2V | Wan-AI/wan2.7-t2v |


This documentation is built and hosted on [Mintlify](https://mintlify.com), a developer documentation platform.
