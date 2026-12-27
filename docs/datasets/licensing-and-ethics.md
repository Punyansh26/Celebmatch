[CelebMatch](../README.md) · [Section index](README.md)

# What can appear in the portfolio?

Keep a source record per photo. Track **access**, **private experiment use**, **display permission** and **redistribution** separately. Mark unknown permissions as unresolved and withhold that use until reviewed. This is a project workflow, not a legal determination.

| Collection | What to verify |
|---|---|
| [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | Original terms restrict use to non-commercial research and restrict copying or publishing dataset images. Leave them out of the website. |
| [FFHQ](https://github.com/NVlabs/ffhq-dataset) | Dataset-level CC BY-NC-SA 4.0 and individual image metadata have distinct requirements. Preserve authors and changes. |
| [AVFS](https://github.com/SonyResearch/a_view_from_somewhere) | Dataset and models use CC BY-NC-SA 4.0. Referenced FFHQ photos have separate terms. |
| Kaggle and film sources | Document original provenance, permitted training use and image permissions. Public availability alone leaves these questions open. |
| [Commons](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia) | Check file-level license, required attribution, adaptations and additional restrictions affecting identifiable people. |

**Record for each item** · Stable ID, original file URL, author, license URL, retrieval date, changes, permitted uses, review date and withdrawal status. Maintain a separate record for model weights and their distribution terms. Exclude unresolved items from public exports.

For a live demo, request a photo the visitor is authorized to use. Process it transiently, avoid retaining images or embeddings and explain what happens on failure. Never add uploads to training without a separate opt-in. Publish aggregated learning curves or synthetic examples when a source photo cannot be shown. Review generated samples for near-copies before sharing.
