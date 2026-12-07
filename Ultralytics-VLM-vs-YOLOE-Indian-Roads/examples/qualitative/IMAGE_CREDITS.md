# New qualitative examples: image credits

These three source photographs are new inputs for a separate qualitative run. They are not the original 29-image video collection. Two files are unchanged originals; the Aronda image is Wikimedia’s 1920-pixel rendition, downloaded unchanged. No prediction boxes have been drawn in advance.

## ppe — Himeji Castle, Japan

Photo: [Kojach](https://www.flickr.com/people/37325040@N07/), [Himeji Castle Construction Workers (4060073031).jpg](https://www.flickr.com/photos/kojach/4060073031/) via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Himeji_Castle_Construction_Workers_(4060073031).jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0). Original downloaded unchanged.

Five construction workers seen from behind, several clear hard hats and work equipment, partial occlusion. No high-visibility vests or held hard hat is clearly visible. Useful hard-hat detection and absent-condition control; not an Indian scene. Do not claim a held-hat example.

For an annotated output, retain this credit and describe the actual changes. CC BY2.0 permits adaptations with the stated credit, source/licence links, and change notice.

## road — Jaipur, Rajasthan, India

Photo: [Wolfgang Sauber](https://commons.wikimedia.org/wiki/User:Xenophon), [Jaipur - Verkehr 2.jpg](https://commons.wikimedia.org/wiki/File:Jaipur_-_Verkehr_2.jpg) via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Jaipur_-_Verkehr_2.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0). Original downloaded unchanged.

Street-level Jaipur traffic with multiple motorcycle/scooter riders, several visible helmets, other head coverings, passengers and an adjacent motorized rickshaw. Good varied-target qualitative scene; partial occlusion and rider-vs-passenger definition require review.

For an annotated output, retain this credit and describe the actual changes. Share-alike applies to the adapted photograph/figure; distribute it under CC BY-SA 4.0.

## desi — Aronda, Maharashtra, India

Photo: [Alexey Komarov](https://commons.wikimedia.org/wiki/User:Alexkom000), [Aronda, Maharashtra, January, 2018.jpg](https://commons.wikimedia.org/wiki/File:Aronda,_Maharashtra,_January,_2018.jpg) via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Aronda,_Maharashtra,_January,_2018.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0). Wikimedia-generated 1920-pixel rendition; downloaded unchanged, no further modifications.

Night roadside scene showing a clear auto-rickshaw and resting cattle beside a small shop. Strong target combination for the desi prompt; low light is an explicit challenge. The shop is not a clear street-food cart.

For an annotated output, retain this credit and describe the actual changes. Share-alike applies to the adapted photograph/figure; distribute it under CC BY-SA 4.0.

## Saved prepared photographs and actual prediction grids

The new qualitative run is distributed in [results.zip](results.zip). Its `prep/ppe_00.jpg`, `prep/road_00.jpg` and `prep/desi_00.jpg` are resized/re-encoded JPEG derivatives of the three photographs credited above. Its `out/grid_ppe_00.jpg`, `out/grid_road_00.jpg` and `out/grid_desi_00.jpg` repeat the respective prepared photograph in three panels with actual VLM1 2B, VLM1 4B and YOLOE-26l predictions, labels and panel titles. No boxes were added by hand. The ZIP’s adjacent `IMAGE_CREDITS.md` and README repeat each full creator/source/license credit, modifications and exact covered filenames; keep those complete credits beside any displayed or reposted grid.

The Himeji prepared photograph and grid are distributed under CC BY 2.0. The Jaipur and Aronda prepared photographs and grids retain CC BY-SA 4.0. The raw scene records correspond to their respective credited source; aggregate CSVs and the manifest cover all three sources. These are new results on three examples, not the original 29-image study or reviewed ground truth.
