# WTT-RSI · ACL 2027 submission files

| File | Use |
| --- | --- |
| `acl2027-rsi-anonymous-review.pdf` | Main OpenReview manuscript. The eight-page body is followed by references and the appendix. |
| `acl2027-rsi-main-text.pdf` | Separate reading copy of the main paper and references. |
| `acl2027-rsi-supporting-material.pdf` | Separate reading copy of the appendices. |
| `acl2027-rsi-latex-source.zip` | Standalone LaTeX project with sections, bibliography, figures, build scripts and ACL style files. |
| `wtt-rsi-software-anonymous.zip` | Anonymous software upload. Includes LaTeX, figure sources, implementation and verification scripts. |
| `wtt-rsi-data-anonymous.zip` | Anonymous data upload. Includes public benchmark derivatives, experimental receipts and aggregate private-cohort results. |
| `wtt-rsi-supplementary-anonymous.zip` | Combined convenience archive for one-step local reproduction. |
| `author-openreview-checklist.md` | Author worksheet for preparing the OpenReview form. |
| `WORKBUDDY-NEXT.md` | Author handoff for follow-up experiments. |
| `SHA256SUMS.txt` | Checksums for the files included with this delivery. |

Extract both software and data ZIPs into the same directory to reproduce the artifact, or extract the combined archive. Follow `wttrsi-artifact/ANONYMOUS_BUNDLE_README.md`. The masked private cohort and its per-item GPT responses stay in restricted storage.

The standalone LaTeX ZIP builds with `make -C paper` after extraction.

Use the combined manuscript PDF, the separate software ZIP and the separate data ZIP for official upload. The two reading-copy PDFs are for navigation and distribution. [ARR submission requirements](https://aclrollingreview.org/cfp#optional-supplementary-materials-appendices-software-and-data)

The author completes the Responsible NLP checklist in the OpenReview form and verifies authorship, conflicts, service contributor nomination and profile metadata. See `author-openreview-checklist.md` for evidence pointers. [ACL 2027 CFP](https://2027.aclweb.org/calls/main/) · [Responsible NLP checklist](https://aclrollingreview.org/responsibleNLPresearch/)
