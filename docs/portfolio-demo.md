# Present CelebMatch

## Résumé entry

**CelebMatch · Computer vision retrieval and model benchmarking**  
Python, PyTorch, OpenCV, FastAPI, SQLite, JavaScript

- Built a portrait retrieval application with face detection, normalized embeddings, cosine ranking, and a SQLite reference gallery. Implemented six PyTorch models spanning contrastive learning, autoencoders, and GANs.
- Designed a person-disjoint benchmark for retrieval, reconstruction, and generation. On a 119-person LFW pilot, the contrastive CNN reached 51.4% Recall@1 versus 42.7% for HOG across 24 held-out identities. The paired interval included zero.

For a one-line version:

> Built CelebMatch, a PyTorch and FastAPI portrait retrieval system that compares six learned models against HOG using person-disjoint LFW evaluation and an interactive architecture walkthrough.

## Four-minute walkthrough

To start with audience participation, open **Try a face**. Pick one of the two demo portraits or choose your own photo, frame the face, and show how changing the crop can change the ranking. This tester works offline.

| Time | Show on the site | Explain |
|---|---|---|
| 0:00–0:40 | **Trace a match**. Click Detect, Crop, Encode, then Rank. Switch between the two portraits. | “I convert each input to a fixed representation and look up visually nearby references. This trace uses the HOG baseline so you can see the actual orientation features. The example is also in the gallery, which explains the perfect self-match.” |
| 0:40–1:20 | **One system, two paths.** | “I compute reference features once and store them in SQLite. At query time I validate one face, apply the same cropper and encoder, L2-normalize the vector, and score it against the gallery. I keep the best photo per person before returning the top results.” |
| 1:20–2:20 | **Inside the models.** Select Contrastive CNN, VAE, and WGAN-GP. Click their projection or objective nodes. | “Contrastive training explicitly shapes the search space. The VAE learns a distribution and uses its mean for deterministic retrieval. With WGAN-GP, I take the critic features before the scalar head. The generator plays a different part of the training loop.” |
| 2:20–3:15 | **Read the evidence.** Show LFW, then toggle the synthetic fixture and try Recall@3. | “I split by person before training. On LFW, the observed Recall@1 gain over HOG was 8.7 points. The confidence interval included zero. The synthetic fixture gave a much larger gap, so I treat those scores as evidence about that fixture.” |
| 3:15–4:00 | **Look at what came out.** Switch from reconstructions to generated samples. | “The denoising autoencoder reconstructed the test images best on both runs. Generation has a separate metric and a different checkpoint. These sample grids let me inspect blur and weak facial structure that a gradient metric can miss.” |

## Live upload demo

Use this command in the local workspace with the prepared LFW checkpoint and gallery, then open [the upload studio](http://127.0.0.1:8000/match). The gallery contains 48 references across 24 names. The static portfolio opens offline and uses its bundled two-portrait trace.

```bash
CELEBMATCH_CHECKPOINT=runs/lfw-portfolio/metric/best.pt \\
CELEBMATCH_INDEX=data/lfw-portfolio-gallery.sqlite \\
CELEBMATCH_REPORT=runs/lfw-portfolio/report.json \\
python -m uvicorn src.celebmatch.app:app --host 127.0.0.1 --port 8000
```

## Interview follow-ups

**Why hold out people?** Near-duplicate photos and known identities make it easier to retrieve familiar examples. A person-disjoint split asks how well the learned representation transfers to new people. Each test identity still needs separate gallery and query photos.

**Why cosine similarity?** L2 normalization removes vector magnitude from the comparison. For unit vectors, the dot product equals cosine similarity, so all reference scores can be computed together with a matrix multiplication.

**Why did the GAN features underperform in retrieval?** The critic learned features for a real-versus-generated objective. That objective can favor artifacts and texture. The contrastive objective explicitly rewards compatible embeddings across different images of the same person.

**What does the bootstrap interval tell you?** I calculated the per-person Recall@1 difference between systems and resampled the same held-out people for both models. The LFW interval was −4.5 to +22.9 percentage points, so this one pilot leaves the improvement uncertain.

**What would measure the actual look-alike experience?** A blinded study where reviewers rate pairs of different people under the same conditions. Recall@1 checks same-person retrieval. User-perceived resemblance asks a separate question. [Study protocol](experiments/10-human-evaluation.md)

**What makes the run reproducible?** The manifest records the selected photos, cropper, split and fingerprint. Run files record settings and seed. Checkpoint selection uses the development set. Progress includes optimizer and RNG state so interruption recovery preserves the experiment.
