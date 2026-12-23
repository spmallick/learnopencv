# Sources and modifications

The original photographs, source identities, licence evidence, prompt keys and model files are listed in provenance.json. The inputs and saved responses were taken from the checksummed [LearnOpenCV Part 1](https://learnopencv.com/nano-banana-3-image-segmentation/) collection. The original source checks were recorded on December 12, 2026. The Part 2 batch was assembled on December 23, 2026. Preserve this information with copies, edits and exports.

## Jaipur street

[Wolfgang Sauber](https://commons.wikimedia.org/wiki/User:Xenophon), [Jaipur - Verkehr 2.jpg](https://commons.wikimedia.org/wiki/File:Jaipur_-_Verkehr_2.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). LearnOpenCV resized and center-cropped the original to 1152 × 768, removed metadata, JPEG encoded it and generated two Nano Banana 3 masks. We decoded and aligned them, recolored the instances, overlaid the bag and its box, enlarged a crop and highlighted the conflict pixels. The processed image, street masks, annotated views, derived annotations, Figures 1 and 3 and street views in the notebook and reviewer remain under CC BY-SA 4.0. Preserve attribution, the licence and a description of any further changes. No endorsement is implied.

## Bicycle and portrait

[Robert Bye, Gray fixie bike leaning on black wall](https://unsplash.com/photos/gray-fixie-bike-leaning-on-black-wall-tG36rvCeqng), [Unsplash License](https://unsplash.com/license). LearnOpenCV resized the photo to 1024 × 683. The saved bicycle cutout is the team’s Nano Banana 3 RGBA response.

[Ayo Ogunseinde, Woman wearing yellow halter top whipping hair](https://unsplash.com/photos/woman-wearing-yellow-halter-top-whipping-hair-MLDQVQL_4_0), [Unsplash License](https://unsplash.com/license). The input was resized to 866 × 1024. The saved RGBA PNG came from the team’s Nano Banana 3 experiment.

For both images LearnOpenCV thresholded the alpha channel, aligned each binary mask, selected source pixels and displayed the foreground on a new background. These credits cover Figure 2, the notebook, the browser and the annotations. Follow the source terms for reuse.

## Woodpile

[Profpcde, Stack of spruce logs near Wernigerode, Germany – front view A](https://commons.wikimedia.org/wiki/File:Stack_of_spruce_logs_near_Wernigerode,_Germany_%E2%80%93_front_view_A.jpg), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). LearnOpenCV resized the photo to 1060 × 795, removed metadata and added two blue bars. We selected sparse probes before inference. The markers were added only to the explanations. Figures 5–7, the notebook, both reviewers and the exports include masks, points, boxes, crops or comparisons derived from that image and the saved Nano Banana 3 response.

## Synthetic references and model results

LearnOpenCV created the board and the ring with the equations in controls.py. Figures 4 and 8 and the cover show LearnOpenCV visualizations of saved predictions, overlays, boxes or comparison against these independent references. The exact controls were computed from geometry. The original Nano Banana 3 response bytes are unchanged.

The people, counter and visible-ring JPEGs came from Gemini Images. The bicycle and hair cutouts came from the team’s saved API experiments. API records for the bag and woodpile are included in raw/referring.json and data/run.json. The prompts are in batch.json. The optional client uses the recorded Part 1 settings and cannot recreate the app or every historical client setting. A new generation may vary. The tutorial’s default path makes no model calls.
