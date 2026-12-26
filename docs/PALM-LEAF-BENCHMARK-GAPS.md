# Other public benchmarks, and what the palm-leaf track still needs

A comparison of this benchmark's real palm-leaf material with public benchmarks and
catalogues for manuscript reading, and the list of gaps that follows from it. It adds to
[`RELATED-WORK.md`](RELATED-WORK.md), which covers benchmark method and model behaviour;
this page covers data, tasks and ground-truth format for palm leaves.

*Checked 25–26 December 2026 by fetching each source page. What was read, and what was
not, is listed under [Read status](#read-status). Numbers are quoted only where the
source states them.*

**Status key:** ✅ done (in this repository) · 🟡 partly done · 🔜 planned · ❌ not started.

---

## Summary: the gaps

| # | Gap | Why | What exists today | Status |
|---|---|---|---|---|
| 1 | More real palm-leaf data | The Southeast Asian palm-leaf benchmark [1] is all real leaves. In our own experiment a line reader trained only on rendered lines made 86 % character errors on real leaves, so rendered subsets do not predict real reading. | 26 real leaves in v1; 133 leaf sides of the same CICT corpus are available | 🟡 |
| 2 | A line-segmentation task | [1] and READ-BAD [5] score finding the lines separately from reading them. | Hand-drawn line boundaries for the CICT leaves are being made now | 🔜 |
| 3 | Line-level ground truth in PAGE XML | The ICFHR 2016 set [3] ships PAGE at line level; HTR-United [4] requires ALTO or PAGE. | Page-level transcriptions only | ❌ |
| 4 | A line-reading track on pre-cut lines | [1] and [3] score reading at word or line level, apart from finding the lines. | Cut lines and scribe's-spelling labels exist outside this repository | 🔜 |
| 5 | A second scribe, with the split stated by leaf and by hand | [1] does not say how its split was made, which is a weakness. Our real leaves are one manuscript in one hand. | None | ❌ |
| 6 | A baseline from a trained reader | [1] reports baselines for every task. | Tesseract only | 🔜 |
| 7 | A record of how labels were checked | In [1], Balinese characters were labelled by philologists. | Open questions for a Tamil reader; blind re-labelling of 5–6 leaf sides planned | 🔜 |
| 8 | A permanent archive and a catalogue entry | [3] is on Zenodo with a licence; [4] lists datasets from a short form. | GitHub only | ❌ |

**Order:** 3, then 2 and 4, then 6. All four can be built from the line boundaries once
they are finished. Items 5, 7 and 8 come after.

---

## 1. What the other benchmarks do

### Southeast Asian palm-leaf benchmark (Balinese, Khmer, Sundanese) [1]

The closest public benchmark to this one.

- **Data:** real leaves only, from three scripts.
- **Tasks:** binarisation, text-line segmentation, isolated character recognition, and
  word recognition and transliteration.
- **Metrics:** each task has its own. Binarisation uses F-measure, PSNR and negative rate
  metric. Line segmentation uses the ICDAR 2013 handwriting segmentation evaluator: a
  line counts as found at a 90 % one-to-one match. Characters use recognition rate. Words
  use an error rate "defined by edit distances between ground truth and recognizer
  output".
- **Baselines:** reported for every task.
- **Ground truth:** Balinese characters were labelled by "Balinese philologists" with the
  Aletheia tool; Khmer with a custom polygon tool; several sets were made by hand.
- **Weaknesses:** the paper does not say whether the train/test split is by page,
  manuscript or writer; it gives no download link and no data licence; the number of
  annotators and the validation protocol are not described. The Khmer set's repository
  [2] carries no licence statement.

### ICFHR 2016 handwriting competition set [3]

- Ground truth "is in PAGE format and it is provided annotated at line level".
- Creative Commons Attribution 4.0, on Zenodo with a permanent record.
- Training set of 400 pages.

### HTR-United catalogue [4]

A dataset listed there "must, at minimum, take the form of":

- ALTO XML and/or PAGE XML files, with segmentation alone or segmentation plus
  transcription;
- the images, where "it must be possible to recompose the link between the XML files and
  the image without any intermediary process such as changing the images' names";
- "a documentation on the context in which the dataset was produced and the rules
  followed to segment and transcribed the documents."

Its example descriptor also records language, script, date range, number of hands,
licence, format, and volume in pages, lines and characters.

### READ-BAD baseline detection [5]

- 2,036 annotated archival document images.
- An evaluation scheme based on baselines that "has no need for binarization and it can
  handle skewed as well as rotated text lines".
- Used by two ICDAR 2017 competitions.

### Documentation standards [6] [7]

- Datasheets for Datasets [6]: motivation, composition, collection process,
  preprocessing and labelling, uses, distribution, maintenance. This repository already
  has one (`docs/DATASHEET.md`).
- Hugging Face dataset cards [7]: a README with licence, language and task tags.

---

## 2. What follows for this benchmark

1. **Real data first.** Bring the remaining CICT leaf sides in, at line level, once their
   line boundaries have been reviewed by hand.
2. **Score segmentation and reading separately.** A line-segmentation task scored with
   the 90 % one-to-one match used in [1], and a line-reading task on pre-cut lines scored
   with character error rate against the scribe's spelling.
3. **Ship PAGE XML.** One file per leaf side with line polygons and line transcriptions,
   named so that it pairs with its image without renaming, as [4] requires.
4. **State the split.** By physical leaf, and by hand once a second scribe is added. No
   leaf contributes lines to both sides of a split.
5. **Publish a trained baseline** next to Tesseract, with its test-set size and the
   number of seeds stated.
6. **Record label checking.** Who checked, how many leaf sides were labelled twice, and
   the agreement between the two.
7. **Archive and list.** A Zenodo record for each release, and an HTR-United descriptor.

---

## Read status

- [1] Sections 2–4 and 5.1–5.4 were read as text. Its tables are images in the web page,
  so no table numbers are quoted here; check the PDF before citing any.
- [2] README only.
- [3] Zenodo record page only.
- [4] Repository README only; the project website returned no body.
- [5] Abstract only. The metric names and the split procedure are in the PDF, which was
  not read.
- [6] Abstract and section 3 of the HTML version.
- [7] The documentation page named below only.
- **Not reached:** the IAM Handwriting Database page (timed out) and the IIIT-Indic-HW-Words
  page (did not resolve). Nothing on this page comes from either.

## Sources

1. Kesiman et al., "Benchmarking of Document Image Analysis Tasks for Palm Leaf
   Manuscripts from Southeast Asia", *Journal of Imaging* 4(2), 43, 2018.
   <https://www.mdpi.com/2313-433X/4/2/43>
2. SleukRith Set repository. <https://github.com/donavaly/SleukRith-Set>
3. Toselli, Romero, Villegas, Vidal, Sánchez, "HTR Dataset ICFHR 2016", Zenodo, 2018.
   <https://zenodo.org/records/1164045>
4. HTR-United, repository README. <https://github.com/HTR-United/htr-united>
5. Grüning, Labahn, Diem, Kleber, Fiel, "READ-BAD: A New Dataset and Evaluation Scheme
   for Baseline Detection in Archival Documents". <https://arxiv.org/abs/1705.03311>
6. Gebru et al., "Datasheets for Datasets". <https://arxiv.org/abs/1803.09010>
7. Hugging Face, "Dataset Cards". <https://huggingface.co/docs/hub/datasets-cards>
