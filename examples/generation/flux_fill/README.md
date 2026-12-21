# FLUX.1 Fill

## Overview

[FLUX.1 Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) is a 12-billion-parameter rectified flow transformer for text-guided image inpainting. Given an image, a mask and a text prompt, it fills the masked regions using the surrounding scene as context.

## Installation

Follow the X-AnyLabeling-Server installation guide ([English](https://github.com/CVHub520/X-AnyLabeling-Server/blob/main/docs/source/en/get_started.md) / [简体中文](https://github.com/CVHub520/X-AnyLabeling-Server/blob/main/docs/source/zh_cn/get_started.md)) to install the `flux_fill` dependencies. Request access to the model on Hugging Face and sign in on the server.

Enable `flux_fill` in the server's `configs/models.yaml` and start the server.

```yaml
enabled_models:
  - flux_fill
```

## Usage

Open the [sample image](https://github.com/CVHub520/X-AnyLabeling-Server/blob/main/assets/demo/images/demo.jpg) in X-AnyLabeling. Press `Ctrl+A`, select **Remote-Server**, connect to your server and choose **FLUX.1 Fill (NF4)**.

### Replace two wall decorations

Click **+Rect** and draw one box around the round wall decoration and another around the small framed picture. Enter `two framed watercolor landscapes on a white wall` and click **Send**.

Both boxes share the same prompt. The upper-right thumbnail shows the result. Click it to open the full image in your system image viewer.

![Two wall decorations selected for replacement with watercolor paintings](.data/multiple.jpg)

### Keep the paintings and replace the dog

Click **Use Result** to display the generated image on the canvas. Click **Clear** to remove the previous boxes, then draw a box around the dog on the sofa. Enter `an orange cat sitting on a gray sofa` and click **Send**. The second result keeps both paintings.

![The second edit replaces the dog with an orange cat and keeps both paintings](.data/history.jpg)

### Browse previous results

Scroll over the thumbnail to switch results and restore each prompt. With **Use Result** enabled, the selected image becomes the input for the next edit. Turn it off to start again from the original.

Reopening the same image with the same model restores the latest preview and prompt. The client saves numbered PNGs and a `history.json` file for each source image. The history includes prompts, box coordinates, seeds, sampling parameters, timings and parent result IDs.

## Notes

- The default output root is `${Workspace}/generations/${model_id}`. To save results beside the image directory, set `generation.output_dir` to `${dataset_dir}/${model_id}` in the server's `configs/auto_labeling/flux_fill.yaml` and restart the server. For example, edits to `/data/images/frame.jpg` then go to `/data/flux_fill/frame/` on the client.
- The [NF4 checkpoint](https://huggingface.co/diffusers/FLUX.1-Fill-dev-nf4) is subject to the original model's non-commercial license.
