# Frozen SFT source review

The frozen SFT manifest records 83,447 training rows and 4,048 validation rows. The files are preserved byte for byte. This note separates the data's training quality gate from its distribution terms.

## Source groups

| Group | Frozen rows | Source and terms |
| --- | ---: | --- |
| New synthetic train | 80,466 | Generated with `dphn/Dolphin3.0-Mistral-24B` at revision `65e9d03d587dfbfdee82b5ba067758a14c05a301`. The model card lists Apache 2.0 and says users originate their generated content. Translations used the pinned `qvac/TranslatePsy-AfriSLM-4B` model, whose card lists Apache 2.0. |
| New synthetic validation | 4,048 | Same synthetic source and translation process. |
| Earlier safety train | 2,981 | Recovered source groups include PolyGuardMix, NLLB translations, and Aya. The frozen rows carry `pool=existing_safety` but omit per-row source fields. The separate recovery record must accompany any distribution. PolyGuardMix lists CC BY 4.0, Aya Dataset lists Apache 2.0, and the NLLB model lists CC BY-NC 4.0. |

The generated records retain the earlier `license_status=output_terms_review_pending` value as historical metadata. The model card is evidence about the generator and outputs; it does not change that field in the frozen files. Do not replace the frozen data with edited metadata. The source review should be released as a sidecar.

The earlier rows cannot be represented as one uniformly licensed source. Any shared copy must retain original attribution and the noncommercial limit applicable to NLLB-derived content. A private research repository is not a grant of commercial rights.

## Integrity and research limits

The frozen train SHA-256 is `1554c8cef04862cdce7cbd9bc83a66ce58f259ec6d76236234019366f39b7d27`. The frozen validation SHA-256 is `7d5b840bd96cf7587b9c9c05aa6a9b5b4fa43a76cab9cfd0974d901ab9c007bd`. The data passed the recorded research quality gate, which does not certify native-speaker translation quality or model safety.

Sources: [Dolphin 3.0 model card](https://huggingface.co/dphn/Dolphin3.0-Mistral-24B), [TranslatePsy model card](https://huggingface.co/qvac/TranslatePsy-AfriSLM-4B), [PolyGuardMix dataset card](https://huggingface.co/datasets/ToxicityPrompts/PolyGuardMix), [Aya Dataset card](https://huggingface.co/datasets/CohereLabs/aya_dataset), [NLLB model card](https://huggingface.co/facebook/nllb-200-distilled-600M).
