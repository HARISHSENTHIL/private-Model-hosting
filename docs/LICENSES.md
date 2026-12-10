# License and launch gates

Last checked: 2026-11-03. This is engineering tracking, not legal advice.

## Huihui Qwen3.8 27B abliterated

- The model repository declares Apache-2.0.
- Engineering status: permitted by the declared model license for commercial
  serving, subject to product safety and applicable law.
- Source: https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated

## FLUX.3 Image Klein (GPU 3, service `image-flux3`)

Replaced Qwen Image 2.1 (Qwen Research License, non-commercial only) on
2026-12-10. The product team reviewed this license and accepted it.

- License: FLUX Kommunity License v1.0. Gated on Hugging Face: the account
  behind `HF_TOKEN` must accept it and BFL's Acceptable Use Policy.
- Commercial use of outputs, and running the model in production to generate
  them, is allowed only while the company plus affiliates stay under
  US$5,000,000 gross annualized revenue, "at any time" (sections 1.e, 2.a).
  Above that, a separate BFL license is required (section 2.b).
- Obligations:
  - Content filtering or human review of outputs before distribution
    (section 2.e(i)). The vLLM-Omni path does not include BFL's NSFW
    classifier, so this deployment needs its own output filter. Until it
    exists, the service stays in the `flux3` Compose profile for internal
    testing only.
  - AI-generated disclosure where applicable law requires it (section 2.e(ii)).
  - No CSAM, non-consensual intimate images, digital replicas or
    rights-of-publicity violations, biometrics, surveillance or military use
    (section 4.a).
  - No use of outputs to train a competing image model (section 4.b).
  - Do not remove notices or circumvent usage restrictions (sections 4.c-d).
- BFL may terminate the license at any time on notice (section 8.b); keep a
  fallback model ready (FLUX.2 Klein 4B is Apache-2.0).
- Not yet reviewed: BFL's Acceptable Use Policy text and whether it limits
  adult content (https://bfl.ai/legal/usage-policy).
- Sources:
  - https://huggingface.co/black-forest-labs/flux-3-image-klein
  - https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md
  - https://bfl.ai/licensing

## LUSTIFY v10 / Krea 2

This checkpoint is a derivative of Krea 2 and has two independent gates.

### Krea base license

- Commercial use is allowed under the community license only while total
  company-wide trailing-12-month revenue is below USD 1,000,000. At or above
  that threshold an enterprise license is required.
- Section 4.2 requires reasonable and appropriate content filters. The AUP
  prohibits CSAM, NCII, rights violations, unlawful explicit content, removal
  of safety measures, and other listed misuse.
- Sources:
  - https://www.krea.ai/krea-2-licensing
  - https://www.krea.ai/krea-2-use-policy

### LUSTIFY uploader permissions

- Civitai API metadata for model `573152` currently reports commercial-use
  flags `RentCivit` and `Image`, while derivatives and alternate licensing are
  disabled. That does not clearly permit operating a general off-platform paid
  inference API.
- Status: **blocked for paid/public API traffic** until the checkpoint author
  grants explicit written permission and counsel confirms both license layers.
- The service remains in Compose's explicit `restricted` profile for internal
  evaluation only.
- Source: https://civitai.com/models/573152

## Hunyuan3D-2

- License: Tencent Hunyuan 3D 2.0 Community License.
- Commercial use is permitted without pre-approval **until** the combined
  product's monthly active users (MAU) exceeds 1,000,000/month. At or above
  that threshold, written approval is required from `hunyuan3d@tencent.com`
  before continuing commercial use.
- The license **excludes the EU, UK, and South Korea entirely** — it does not
  grant rights to users located in those jurisdictions, regardless of MAU.
  This requires a geo-block at ingress, not just a MAU counter.
- The license prohibits using outputs to train or improve a competing AI
  model (no-model-improvement / no-distillation clause).
- Status: **commercially usable today for the image-to-3D path**, subject to
  MAU tracking and the geo-exclusion being enforced before public launch.
  Engineering tracking only — counsel should confirm before relying on this.
- **Text-to-3D path is a special case**: it depends on `image-flux3` output
  (FLUX.3 Image Klein since 2026-12-10) as an intermediate preprocessing step
  (see `docs/ARCHITECTURE.md` -> Gated 3D). Therefore **the text-to-3D path
  inherits the FLUX Kommunity License terms in the section above** (revenue
  threshold, output filtering), on top of Hunyuan3D-2's own. Do not treat
  Hunyuan3D-2 as a single uniformly-licensed feature — gate the two input
  paths independently if their license status differs.
- The service remains in Compose's explicit `gated` profile (distinct from
  LUSTIFY's `restricted` — this is an MAU/geo gate, not a safety gate).
- Sources:
  - https://github.com/Tencent-Hunyuan/Hunyuan3D-2
  - https://huggingface.co/tencent/Hunyuan3D-2

## Launch checklist

- [ ] FLUX.3 Klein output content filter in front of port 8002, then the
      `flux3` Compose profile removed.
- [ ] FLUX.3 Klein: company + affiliate revenue tracked against the US$5M
      threshold; BFL license in place before crossing it.
- [ ] BFL Acceptable Use Policy reviewed against HeyChat's image use cases.
- [ ] Written LUSTIFY author permission for the intended API/business model.
- [ ] Krea enterprise license if the revenue threshold applies.
- [ ] Counsel confirms all checkpoint/base-model terms and jurisdictions.
- [ ] Required attribution and notices shipped.
- [ ] LUSTIFY safety controls, age assurance, consent/NCII response, abuse
      reporting, and moderation have passed launch review.
- [ ] Hunyuan3D-2 MAU tracking in place and reviewed before crossing
      1,000,000 monthly active users.
- [ ] Hunyuan3D-2 geo-block for EU/UK/South Korea enforced at ingress.
- [ ] Hunyuan3D-2's text-to-3D path launched only once FLUX.3 Klein's
      obligations above are met.
