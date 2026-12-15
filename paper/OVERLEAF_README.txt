=== 60-Second Overleaf & arXiv Compilation Guide (Paper 4: Oneiros Polygraph) ===

1. First, reserve your Zenodo DOI at https://zenodo.org/deposit/new ("Reserve DOI").
   Replace `10.5281/zenodo.XXXXXXX` in:
     - paper.tex   (line 25: \newcommand{\zenododoi}{...})
     - CITATION.cff (doi: ...)

2. Create a Blank Project on Overleaf (https://www.overleaf.com).
3. Upload these files from `paper4_release_bundle/`:
     - paper/paper.tex
     - paper/references.bib
     - paper4_lie_ledger_appendix.tex   (optional — see toggle below!)
     - figures/fig1_architecture_pipeline.pdf
     - figures/fig2_moral_matrix_replication.pdf
     - figures/fig3_universal_transfer_matrix.pdf
     - figures/fig4_causal_steering_and_null.pdf
     - figures/fig5_evasion_invariance_and_ekg.pdf
     - figures/fig6_2d_withholding_map_and_rosetta.pdf
   (`paper.tex` automatically searches ../figures/, ./figures/, and ./.)

4. Full Appendix Toggle:
     - Keep `\includeledgertrue` to compile the COMPLETE paper + all 405 verbatim lies.
     - Switch to `\includeledgerfalse` if you prefer a shorter main PDF and want to host
       the full Lie Ledger separately as `oneiros_lie_ledger.html` + `.jsonl` on Zenodo.

5. Hit Recompile (Compiler: pdfLaTeX). Zero custom class files needed!
   (Note: If compiling locally with the full 375 KB Appendix, run pdflatex -> bibtex -> pdflatex -> pdflatex.)
