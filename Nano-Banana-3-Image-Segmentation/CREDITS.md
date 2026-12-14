# Image credits and provenance

## Jaipur photograph and all derivatives

[Wolfgang Sauber](https://commons.wikimedia.org/wiki/User:Xenophon), [Jaipur - Verkehr 2.jpg](https://commons.wikimedia.org/wiki/File:Jaipur_-_Verkehr_2.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The 3,312 × 2,284 original was resized, center-cropped to 1,152 × 768, stripped of metadata and JPEG encoded. LearnOpenCV used Google Gemini Images with Nano Banana 3 to generate masks, then decoded colors, overlaid regions, drew annotations, cropped details and assembled comparisons in Python. This credit and the same CC BY-SA 4.0 licence apply to the processed photograph, street masks, annotation derivatives, notebook street illustrations and figures 1, 2, 3 and 8. Keep the credit and licence with copies and disclose further changes. No endorsement is implied.

The same credit and licence cover the additional bag mask in api-example/referring.png. LearnOpenCV sent the processed Jaipur photograph and the referring prompt to Google’s Gemini Interactions API on December 12, 2026. The PNG bytes are unchanged. The notebook aligns the mask, crops all three views and enlarges them for inspection.

The corresponding task names are binary, binary2, binary3, semantic, semantic2, semantic3, instances, guided, referring, reasoning and absent.

## Bicycle photograph and all derivatives

[Robert Bye](https://unsplash.com/photos/gray-fixie-bike-leaning-on-black-wall-tG36rvCeqng), gray fixie bike leaning on black wall, [Unsplash License](https://unsplash.com/license). The LearnOpenCV team reduced the original to 1,024 × 683. The saved transparent Nano Banana 3 cutout is from the team's December 2026 experiment on that photograph. The part mask is a separate Gemini Images result. Modifications include resizing, background extraction, thresholding, contour filling, coloring, cropping, annotations and panel layout. Applies to bicycle, parts, figures 4 and 7a and the cover. Preserve credit and abide by the source terms.

## Portrait and hair detail

[Ayo Ogunseinde, Woman wearing yellow halter top whipping hair](https://unsplash.com/photos/woman-wearing-yellow-halter-top-whipping-hair-MLDQVQL_4_0), [Unsplash License](https://unsplash.com/license). LearnOpenCV resized the source photograph to 866 × 1,024, removed metadata and used a saved Nano Banana 3 transparent cutout of the woman. The 920 × 1,088 PNG in raw/hair.png is unchanged. The alpha channel, thresholded mask, composites, annotated crop, Figure 7b, notebook and interactive detail derive from this image. Please keep the credit and source information with them.

## Synthetic controls

LearnOpenCV created the ring and counter inputs and exact reference geometry in controls.py. Nano Banana 3 generated the maps for visible, amodal and dense. Figures 5 and 6 combine those maps and inputs with explanatory annotations. The software-generated references are independent of the model.

## Model and code

The JPEG responses were saved at full size from the Gemini app on December 12, 2026. No local edits were made to the downloaded bytes. The bicycle and portrait PNGs are the original saved RGBA cutouts. Each input, raw result and prompt file is listed in checksums.json. See provenance.json for the source ledger. Rendered panels are for viewing. Read the files under raw/ for analysis.

The implementation is written for this tutorial. Google LLC's [Gemini cookbook](https://github.com/google-gemini/cookbook/blob/main/quickstarts/Promptable_visual_perception.ipynb) explains prompt patterns and generation interfaces. No Google sample photographs or notebook output panels are included.

## Woodpile and forest

[Profpcde, Stack of spruce logs near Wernigerode, Germany – front view A](https://commons.wikimedia.org/wiki/File:Stack_of_spruce_logs_near_Wernigerode,_Germany_%E2%80%93_front_view_A.jpg), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The 4,032 × 3,024 photograph was resized to 1,060 × 795 for logs.png. LearnOpenCV added two opaque bands in logs_split.png.

[Wilfredo Rodríguez, Conifer plantation in autumn, Quebec City](https://commons.wikimedia.org/wiki/File:Conifer_plantation_in_autumn,_Quebec_City.jpg), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The 8,150 × 5,433 photograph was resized to 1,200 × 800 for forest.png. LearnOpenCV added one opaque band in forest_split.png.

We removed metadata and saved the resized photos as PNGs. Each input went to Nano Banana 3 through the Gemini Interactions API once. The PNG responses are unchanged in raw/. The adjacent JSON files record model settings, prompts, hashes and token usage. We selected the test points before inference. The numbered pairs, markers and enlarged details appear only in the explanations. The photographs, output maps and crops in figures 9–11 and the notebook retain these source credits. The marked points identify objects. They are not pixel-level reference masks.
