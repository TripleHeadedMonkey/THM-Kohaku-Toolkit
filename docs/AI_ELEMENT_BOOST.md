# AI Element Boost (experimental)

AI Element Boost prepares optional masks of important faces or people in a MOSS Base dataset. Inside an accepted mask, details get more weight. The full image and its original caption still train. When no mask passes, that image trains normally. It does not make a new image, change a caption, or remove an image from the dataset.

Masks are experimental, imperfect, and subject to improvement. They can miss details or include part of a neighbour. The automated check skips uncertain mask candidates; it is not a guarantee. The existing Element Boost detector and file/alpha mask options are unchanged.

## 1. Prepare the cache separately

Use a flat image folder with unique filenames and matching caption files, for example `portrait.png` and `portrait.txt`. The prep stage uses the original captions; Prompt Poker captions work without conversion. A missing or empty caption produces no boost for that image.

Preparation is local and currently tested on Windows with an RTX 3090. Use a trusted local llama.cpp server build with Qwen vision support and a compatible Qwen vision GGUF plus matching projector. Use a separate CUDA ComfyUI checkout and Python environment with `TextEncodeQwenImage21`, a compatible Qwen Image 2.1 Turbo editor, matching Qwen image text encoder and RGBA VAE. Install NumPy, Pillow and OpenCV in the environments used for preparation. An ordinary RGB-only VAE will not produce a valid mask. This release does not bundle or download models. Model loading can take significantly longer than processing an individual image; close other GPU workloads and allow space for the working files and system paging.

Create a local JSON configuration (paths below are examples, relative to the JSON file):

```json
{
  "vision_exe": "llama.cpp/llama-server.exe",
  "vision_model": "models/qwen-vision.gguf",
  "vision_projector": "models/mmproj.gguf",
  "editor_python": "ComfyUI/.venv/Scripts/python.exe",
  "comfy_root": "ComfyUI",
  "editor_diffusion": "models/qwen-image-edit.safetensors",
  "editor_encoder": "models/qwen-image-text-encoder.safetensors",
  "editor_vae": "models/qwen-image-rgba-vae.safetensors"
}
```

The tested setup used a local Qwen 35B vision build and Qwen Image 2.1 Turbo INT8 ConvRot. If the editor weights are already split into safetensors shards, `editor_diffusion` can point to a JSON file with a `parts` list of sibling safetensors filenames.

From the Toolkit folder, run this with a Python environment containing Pillow, NumPy and OpenCV:

```text
python backend/prepare_ai_element_boost.py --dataset /path/to/images --output /path/to/new-cache --models /path/to/models.json --regions both
```

Choose `--regions face`, `character`, or `both`. Use `--caption-ext` if the dataset uses another extension. The two model stages run in separate processes and are unloaded before training. Keep the new cache folder outside the dataset. The cache holds only mask images and a receipt; use the original image folder for training.

## 2. Use it in the Toolkit

In the MOSS Base job's dataset, set **Prepared AI Element Boost Cache Folder** to the finished cache. This is opt-in for each dataset. Leave external masks, image alpha, mask blur/invert, and legacy Element Boost off for that dataset. The default weight outside the selected area is **0.75**, versus **1.0** inside. All accepted masks share one weight map and the original full caption; this is not regional text conditioning or crop training. Keep the cache unchanged for checkpoint resume. If an original image or caption changes, prepare a new cache.

If a whole-person mask covers another person, preparation tries a closer view and then a neighbour-guided retry. If both still fail, it does not use that mask. The source pixels and full caption are not replaced with anything the editor generates.

## What was tested

The prototype separated both people in a known case where both original masks had included the entire pair. Three separate Prompt Poker scenes kept six people distinct; one mask needed removal of a disconnected prop. These are small checks, not a general accuracy score or a guarantee on crowds. No test images or model weights are included.
