# Review 2: Chapter V, Chapter VI, Appendix A/C. Items 2, 4, 6, 9, 11, 14, 19, 22.
import re
from pathlib import Path

src = (Path(__file__).resolve().parents[2] / "paper/thesis-humanized.tex").read_text()

EDITS = [
    # ---------------- claims table
    ("The channel effect dominates the accent effect & Table~\\ref{tab:fourcell},\nFig.~\\ref{fig:effectsci} & $\\Delta_{\\mathrm{ch}}$ smaller than\n$\\Delta_{\\mathrm{acc}}$ in any cell \\\\",
     "The channel effect dominates the language effect & Table~\\ref{tab:contrasts},\nFig.~\\ref{fig:effectsci} & $\\Delta_{\\mathrm{ch}}$ smaller than\n$\\Delta_{\\mathrm{lang}}$ for MelCNN or LCNN on any seed \\\\"),
    ("The pre-registered gate returns NO-GO for MelCNN & ``Gate outcome'',\nTable~\\ref{tab:allruns} & A seed whose $\\Delta_{\\mathrm{int}}$ clears the GO rule \\\\",
     "The pre-registered rule returns NO-GO for MelCNN, direction negative & Section~\\ref{sec:gate1},\nTable~\\ref{tab:allruns} & A seed whose $\\Delta_{\\mathrm{int}}$ clears the GO rule \\\\\nThe sign is not established beyond these three models & Table~\\ref{tab:pooled} & An across-seed interval that excludes zero \\\\"),
    ("The interaction is negative because operating range is gone, not because accent\nis masked & ``Stability across architectures and codecs'', Fig.~\\ref{fig:headroom} & A detector with",
     "The interaction is negative because operating range is gone, not because the language cue\nis masked & Section~\\ref{sec:codecstab}, Fig.~\\ref{fig:headroom} & A detector with"),
    ("Accent-aware training buys back $4.5$ points on shifted speech &\n``The secondary gate: does training on the shifted accent help?'', Table~\\ref{tab:gate} & A size-matched control that gains\nas much as the treated arm \\\\",
     "Training on the shifted language buys back $4.5$ points on shifted speech &\nSection~\\ref{sec:gate2}, Tables~\\ref{tab:gate} and \\ref{tab:gatecomp} & A size-matched control that gains\nas much as the treated arm \\\\"),
    ("The conclusions do not depend on the metric & ``Which detector performed best'',\nFig.~\\ref{fig:metricagreement} & A cell where EER and AUC order the detectors\ndifferently \\\\",
     "The conclusions do not depend on the metric & Section~\\ref{sec:metricsdef},\nFigs.~\\ref{fig:metricagreement} and \\ref{fig:metricsall} & A cell where EER and AUC order the detectors\ndifferently \\\\"),
    ("``The demonstration service'', \\texttt{test\\_demo\\_smoke} &", "Section~\\ref{sec:deploy}, \\texttt{test\\_demo\\_smoke} &"),
    ("\\caption{Each headline claim, the table or figure that carries it, and the observation that would overturn it.}",
     "\\caption{Headline claims and their falsifiers.}"),
    ("Two rows need a word more than the rest. The instrument failure (Appendix B) is a claim in the negative",
     "Table \\ref{tab:claims} lists each claim beside the evidence that carries it. Two rows need a word more than the rest. The instrument failure (Appendix B) is a claim in the negative"),
    ("it inverts the ordering in two cells (``Which detector performed best''). The claim is thus restricted to EER and AUC, as stated in the table.",
     "once corrected, it still inverts the ordering in cell $B$ (Section \\ref{sec:champion}). The claim is thus restricted to EER and AUC, as stated in the table."),
    # ---------------- discussion
    ("All three pre-registered seeds came back NO-GO. The literal reading of NO-GO in the pre-registration, which reads as ``additive'', would allow the current approach of testing one robustness axis at a time. The data do not support that reading either. The mean interaction is $-9.53$ points: on this corpus and detector the codec \\emph{absorbs} part of the accent penalty rather than compounding it. This is the outcome the design was built to separate and the motivating hypothesis did not expect: the channel leaves the accent cue without anything to destroy.",
     "All three pre-registered seeds came back NO-GO. Read literally, NO-GO means ``additive'', and that reading would endorse the current practice of testing one robustness axis at a time. The data do not support it. The verdict and the direction are different facts: the verdict is NO-GO, and the direction of all three seeds is negative, with a mean of $-9.53$ points. On this corpus and detector the codec \\emph{absorbs} part of the language penalty rather than compounding it, because it leaves the language cue nothing to destroy. The rule, written before the data, had no category for this outcome; a revised rule would report the direction as a separate field, as Appendix A now does."),
    ("More than the pilot's, but not enough to say a general law. Two of the three bootstrap intervals exclude zero, which establishes the sign for MelCNN on this split; each seed's interval is still $10$--$24$ points wide, and the cluster count is unchanged at 16. The defensible claim is: \\emph{for a detector with little headroom left after the codec, the two shifts are sub-additive, and the interaction is large}. It is not: \\emph{accent and channel interact in general} --- LCNN, with three times the headroom, arrives at zero. The reduced-scale checks narrow the claim further: across five folds the interaction is negative four times and positive once, and in the reverse training direction it is positive on two of three seeds.",
     "Less than two intervals out of three suggests. Each seed's interval holds that seed's model fixed, is $10$--$30$ points wide and rests on 16 matched books. Combined across seeds (Table \\ref{tab:pooled}), the interval for MelCNN's mean interaction runs from $-21.4$ to $+2.4$ points: the sign is consistent but zero cannot be ruled out with three seeds, and Holm's correction across detectors does not change that reading. The defensible claim is therefore narrow: \\emph{on this corpus, for a detector with little headroom left after the codec, every seed measured a sub-additive interaction}. It is not: \\emph{language and channel interact in general} --- LCNN, with three times the headroom, arrives at zero, and RawNet2's pooled estimate is positive. The reduced-scale checks narrow the claim further: across five folds the interaction is negative four times and positive once, and in the reverse training direction it is positive on two of three seeds."),
    ("The channel shift costs $30.8$ EER points on matched-accent speech, five times the 5.30-point codec degradation reported by \\citet{shi2025addc}. On a clean channel the accent penalty is $5.4$ points. Both reproduce in every seed of every detector that trains. If the thesis needs one number that survives its own error bars, it is that telephone compression remains the dominant threat to audio deepfake detection: under G.711 A-law at 8 kHz, a detector with a $3.1\\%$ clean EER runs at $33.9\\%$.",
     "The channel shift costs $30.8$ EER points on matched-language speech, five times the 5.30-point codec degradation reported by \\citet{shi2025addc}. On a clean channel the language penalty is $5.4$ points. Both are positive on every seed of MelCNN and LCNN, the two detectors that converged. If the thesis needs one number that survives its own error bars, it is that telephone compression is the dominant threat measured here: under G.711 A-law at 8 kHz, a detector with a $3.1\\%$ clean EER runs at $33.9\\%$, and the same direction holds under G.711 $\\mu$-law and Opus at reduced scale (Section \\ref{sec:codecstab})."),
    ("Neither field's evaluation protocol is wrong, but each is conditional. A clean-channel accent result is a statement about an easier channel than the deployment channel;",
     "Neither field's evaluation protocol is wrong, but each is conditional. A clean-channel language or accent result is a statement about an easier channel than the deployment channel;"),
    ("These runs indicate that the two are not independent, which is reason enough not to add their effects and enough reason for codec robustness claims to report the headroom the detector has left.",
     "These runs suggest that the two may not be independent, which is reason enough not to add their effects without checking, and for codec-robustness claims to report the headroom the detector has left."),
    ("The gate says something the interaction does not: accent-aware training works, and it works for the reason the protocol says it should. The size-matched control is what makes that reading safe; without it the gain would be ``more data helps'', true but uninteresting. With it, the gain is ``accent-matched data helps and equal-sized mismatched data does not'', which is a result someone can act on.",
     "The gate says something the interaction does not: training data in the shifted language helps, and more English data of the same size does not. The size-matched control is what makes that reading safe; without it the gain would be ``more data helps'', true but uninteresting. The composition table (Table \\ref{tab:gatecomp}) sets its limit: the treated arm adds German speech of both classes, so the result is about German training data as a whole, not about German bona fide speech alone."),
    # ---------------- limitations
    ("\\subsection{Language is not accent.} MLAAD varies by \\emph{language}. Both the\npilot and the full-scale run use this pre-registered operationalisation; the\ncloser construct, English accent variation among L2 speakers, needs\nVCTK/L2-ARCTIC and has not been run. An effect of language may include phonetic,\nlexical and recording-population differences that an accent effect would not.",
     "\\subsection{Language is not accent.} MLAAD varies by \\emph{language}, and this thesis reports a language shift (Section \\ref{sec:accentop}). An effect of language includes phonetic, lexical and recording-population differences, and in this corpus also different books and narrators, that an accent effect would not. The pre-registration called the axis ``accent''; the claims here are about language only. Within-language accent, English read by speakers of different first languages, needs VCTK or L2-ARCTIC and has not been run."),
    ("\\subsection{Synthetic prosody is flattened.} Synthetic speech may flatten the rhythm of the target language toward that of\nthe language it was primarily trained on, which would make the accent signal weaker in the fakes. This was not measured: the accent-classifier check that would quantify how much accent survives in the fakes was never run, so the accent contrast may be a lower bound.",
     "\\subsection{Synthetic speech carries less of the language.} Synthetic speech may flatten the rhythm of the target language toward that of the language its generator was mainly trained on. This was measured on the pilot corpus: a language classifier trained on bona fide audiobooks tells English from German at $0.918$ balanced accuracy on held-out books (95\\% CI $[0.837, 0.982]$) and at $0.697$ ($[0.595, 0.783]$) on the fakes generated from those books, so about three quarters of the language cue survives synthesis (a label-permuted control scores $0.340$). The language contrast in the spoof class is therefore weaker than in the bona fide class, and the measured language effect may be a lower bound. The check was run once, at speaker level, on MLAAD-tiny, not on the full-scale corpus."),
    ("\\subsection{Three seeds, sixteen clusters.} Three seeds bound run-to-run variance\nbut do not estimate it precisely.",
     "\\subsection{Three seeds, sixteen clusters.} Three seeds bound run-to-run variance\nbut do not estimate it precisely; with them the across-seed interval for every detector covers zero (Table \\ref{tab:pooled})."),
    ("\\subsection{The ASVspoof reproduction is outstanding.} The 2019 LA attempt\nfailed on AASIST (10.50\\% against 0.83\\%).",
     "\\subsection{The ASVspoof reproduction is outstanding.} The 2019 LA attempt\nfailed on AASIST (10.50\\% against 0.83\\%), and the pipeline differs from the published recipe in six settings (Table \\ref{tab:aasistaudit}); the retraining that would show which one matters was not run."),
    ("so the analyses under ``Checks requested at review'' ran on MLAAD-tiny,", "so the analyses in Section \\ref{sec:reviewchecks} ran on MLAAD-tiny,"),
    # ---------------- conclusion
    ("On RQ1, the pre-registered rule returned NO-GO on all three seeds, with a point estimate in the sub-additive direction: the codec absorbs the accent penalty rather than compounding it. For the primary detector the estimate is $-9.53 \\pm 4.78$ points and two of three intervals exclude zero, so the sign is clear on this split, though reduced-scale checks show it does not hold across folds or in the reverse training direction.",
     "On RQ1, the pre-registered rule returned NO-GO on all three seeds, and the direction was negative on all three: the codec absorbed part of the language penalty rather than compounding it. For the primary detector the estimate is $-9.53 \\pm 4.78$ points. Two of three per-seed intervals exclude zero, but the interval across seeds, $[-21.4, +2.4]$, does not, and reduced-scale checks show the sign does not hold across folds or in the reverse training direction. The thesis therefore reports a consistent direction on this corpus, not an established effect."),
    ("The firm result, however, is the one below the interaction: a telephone codec costs $30.8$ EER points on speech whose accent the detector was trained on,",
     "The firm result, however, is the one below the interaction: a telephone codec costs $30.8$ EER points on speech in the language the detector was trained on,"),
    ("Two further results stand on their own. On RQ3 the gate passes with a size-matched control, and again when both arms are matched in class balance: accent-matched training recovers $4.51$ points on the shifted-accent cell while an equal-sized English top-up recovers nothing (it is $0.38$ points worse), so the gain is the accent data.",
     "Two further results stand on their own. On RQ3 the gate passes with a size-matched control, and again when both arms are matched in class balance: training that includes the shifted language recovers $4.51$ points on the shifted-language cell while an equal-sized English top-up recovers nothing (it is $0.38$ points worse), so the gain comes from the German data, bona fide and spoof together."),
    ("A robustness table should therefore report the channel and accent condition under which each entry was obtained,",
     "A robustness table should therefore report the channel and the language or accent condition under which each entry was obtained,"),
    ("\\emph{Treat accent-matched training as supported, and size the control.} The gate passed at $4.51$ points against a $3.0$-point threshold on every seed, with a size-matched control that gained nothing ($0.38$ points worse). The recommendation is not only to use accent-matched data where the deployed accent is known,",
     "\\emph{Treat language-matched training as supported, and size the control.} The gate passed at $4.51$ points against a $3.0$-point threshold on every seed, with a size-matched control that gained nothing ($0.38$ points worse). The recommendation is not only to use training data in the deployed language where it is known,"),
    ("\\emph{Budget for the channel in deployment thresholds.} A matched-accent detector that reads $3.1\\%$ on clean speech reads $33.9\\%$ under G.711. An operating threshold calibrated on clean audio is not a threshold that holds in the field, and the calibration has to be done on transcoded audio.",
     "\\emph{Budget for the channel in deployment thresholds.} A matched-language detector that reads $3.1\\%$ on clean speech reads $33.9\\%$ under G.711. An operating threshold calibrated on clean audio is not a threshold that holds in the field (Section \\ref{sec:calibration}), and the calibration has to be done on transcoded audio."),
    ("  \\item \\textbf{English accent operationalisation.} Run the same four-cell design\n        with VCTK and L2-ARCTIC, so the accent axis is accent rather than\n        language.",
     "  \\item \\textbf{Within-language accent.} Run the same four-cell design\n        with VCTK and L2-ARCTIC, so the second axis is accent rather than\n        language."),
    ("  \\item \\textbf{Full-scale codec sweep.} The three-codec comparison exists only\n        at pilot scale.",
     "  \\item \\textbf{Full-scale codec sweep.} The three-codec comparison exists only\n        at reduced scale."),
    ("  \\item \\textbf{An ASVspoof 5 reproduction.} It would anchor the absolute EERs\n        and make the results comparable to published work.",
     "  \\item \\textbf{AASIST on its published recipe.} Retrain AASIST with the authors' configuration, then change one setting of Table \\ref{tab:aasistaudit} at a time, to find which difference broke it.\n  \\item \\textbf{An ASVspoof 5 reproduction.} It would anchor the absolute EERs\n        and make the results comparable to published work."),
    # ---------------- Appendix A metric matrix
    ("MelCNN (primary) & B & 3 & $33.91$ & $4.88$ & $0.7346$ & $0.0417$ & $1.744$ & $1.429$ \\\\", "MelCNN (primary) & B & 3 & $33.91$ & $4.88$ & $0.7346$ & $0.0417$ & $0.946$ & $0.068$ \\\\"),
    ("MelCNN (primary) & D & 3 & $29.76$ & $1.67$ & $0.7712$ & $0.0114$ & $1.705$ & $1.223$ \\\\", "MelCNN (primary) & D & 3 & $29.76$ & $1.67$ & $0.7712$ & $0.0114$ & $0.999$ & $0.001$ \\\\"),
    ("RawNet2 & C & 3 & $31.75$ & $2.81$ & $0.7295$ & $0.0332$ & $1.837$ & $0.481$ \\\\", "RawNet2 & C & 3 & $31.75$ & $2.81$ & $0.7295$ & $0.0332$ & $1.000$ & $0.000$ \\\\"),
    ("RawNet2 & D & 3 & $40.33$ & $2.70$ & $0.6290$ & $0.0333$ & $2.050$ & $0.327$ \\\\", "RawNet2 & D & 3 & $40.33$ & $2.70$ & $0.6290$ & $0.0333$ & $1.000$ & $0.000$ \\\\"),
    ("AASIST & C & 1 & $46.92$ & $0.00$ & $0.5558$ & $0.0000$ & $1.942$ & $0.000$ \\\\", "AASIST$^\\dagger$ & C & 1 & $46.92$ & $0.00$ & $0.5558$ & $0.0000$ & $1.000$ & $0.000$ \\\\"),
    ("AASIST & D & 1 & $47.00$ & $0.00$ & $0.5445$ & $0.0000$ & $1.627$ & $0.000$ \\\\", "AASIST$^\\dagger$ & D & 1 & $47.00$ & $0.00$ & $0.5445$ & $0.0000$ & $1.000$ & $0.000$ \\\\"),
    ("AASIST & A & 1 & $37.67$ & $0.00$ & $0.6929$ & $0.0000$ & $0.799$ & $0.000$ \\\\", "AASIST$^\\dagger$ & A & 1 & $37.67$ & $0.00$ & $0.6929$ & $0.0000$ & $0.799$ & $0.000$ \\\\"),
    ("AASIST & B & 1 & $38.50$ & $0.00$ & $0.6841$ & $0.0000$ & $0.830$ & $0.000$ \\\\", "AASIST$^\\dagger$ & B & 1 & $38.50$ & $0.00$ & $0.6841$ & $0.0000$ & $0.830$ & $0.000$ \\\\"),
    ("\\caption{Every cell, detector and metric, shown as mean and sample sd over seeds.}", "\\caption{All metrics, every cell and detector.}"),
    ("\\noindent\\textit{Note.} AASIST ran a single seed, so its sd is zero by construction. AUC is higher-is-better, while EER and min t-DCF are lower-is-better.",
     "\\noindent\\textit{Note.} Mean and sample sd over seeds. min t-DCF is the corrected value, $\\min(\\text{reported}, 1)$ (Section \\ref{sec:metricsdef}); before correction five cells read above 1. $^\\dagger$Unconverged, one seed, so its sd is zero by construction. AUC is higher-is-better, while EER and min t-DCF are lower-is-better."),
    ("Chapter IV reports the cell means and picks one metric per argument. This appendix prints the full matrix",
     "Chapter IV reports the cell means and picks one metric per argument. Table \\ref{tab:metricsfull} prints the full matrix"),
    ("min t-DCF reproduces the ordering in cells $A$ and $C$ and inverts it in cells $B$ and $D$: MelCNN's min t-DCF in cell $B$ is $1.744$, worse than AASIST's $0.830$, although MelCNN's EER there is $33.9\\%$ against AASIST's $38.5\\%$. Both readings are of near-chance detectors, and the metric's asymmetric cost rates are what move, not the detectors' discrimination.",
     "Corrected min t-DCF reproduces the ordering in cells $A$, $C$ and $D$ and inverts it in cell $B$: MelCNN's value there is $0.946$, worse than AASIST's $0.830$, although MelCNN's EER is $33.9\\%$ against AASIST's $38.5\\%$. Both readings are of near-chance detectors, and the metric's asymmetric cost rates are what move, not the detectors' discrimination. Seven of the sixteen values sit within $0.05$ of 1, the cost of a system that flags nothing."),
    # ---------------- intervals
    ("The gate's uncertainty is the thing the chapter leans on hardest and it is compressed there into one interval per detector. Here it is at run level.",
     "The gate's uncertainty is the thing the chapter leans on hardest. Table \\ref{tab:intervals} gives it run by run, with the verdict and the direction as separate columns."),
    ("Detector & seed & $\\Delta_{\\mathrm{int}}$ & CI low & CI high & width & excludes 0 \\\\",
     "Detector & seed & $\\Delta_{\\mathrm{int}}$ & CI low & CI high & width & excludes 0 & verdict & direction \\\\"),
    ("\\begin{tabular}{@{}lcccccl@{}}\n\\toprule\nDetector & seed & $\\Delta_{\\mathrm{int}}$",
     "\\begin{tabular}{@{}lcccccccl@{}}\n\\toprule\nDetector & seed & $\\Delta_{\\mathrm{int}}$"),
    ("MelCNN (primary) & 0 & $-14.88$ & $-19.07$ & $-2.09$ & $16.98$ & yes \\\\", "MelCNN (primary) & 0 & $-14.88$ & $-19.07$ & $-2.09$ & $16.98$ & yes & NO-GO & negative \\\\"),
    ("MelCNN (primary) & 1 & $-5.67$ & $-23.86$ & $+6.27$ & $30.12$ & no \\\\", "MelCNN (primary) & 1 & $-5.67$ & $-23.86$ & $+6.27$ & $30.12$ & no & NO-GO & negative \\\\"),
    ("MelCNN (primary) & 2 & $-8.04$ & $-12.09$ & $-2.26$ & $9.84$ & yes \\\\", "MelCNN (primary) & 2 & $-8.04$ & $-12.09$ & $-2.26$ & $9.84$ & yes & NO-GO & negative \\\\"),
    ("LCNN & 0 & $+1.42$ & $-3.30$ & $+11.04$ & $14.34$ & no \\\\", "LCNN & 0 & $+1.42$ & $-3.30$ & $+11.04$ & $14.34$ & no & NO-GO & near zero \\\\"),
    ("LCNN & 1 & $-5.61$ & $-24.02$ & $+13.44$ & $37.46$ & no \\\\", "LCNN & 1 & $-5.61$ & $-24.02$ & $+13.44$ & $37.46$ & no & NO-GO & negative \\\\"),
    ("LCNN & 2 & $+4.58$ & $-0.73$ & $+12.78$ & $13.51$ & no \\\\", "LCNN & 2 & $+4.58$ & $-0.73$ & $+12.78$ & $13.51$ & no & INCONCL. & positive \\\\"),
    ("RawNet2 & 0 & $+6.42$ & $-1.71$ & $+9.89$ & $11.60$ & no \\\\", "RawNet2 & 0 & $+6.42$ & $-1.71$ & $+9.89$ & $11.60$ & no & INCONCL. & positive \\\\"),
    ("RawNet2 & 1 & $+1.39$ & $-8.29$ & $+12.26$ & $20.55$ & no \\\\", "RawNet2 & 1 & $+1.39$ & $-8.29$ & $+12.26$ & $20.55$ & no & NO-GO & near zero \\\\"),
    ("RawNet2 & 2 & $+7.67$ & $-3.48$ & $+12.62$ & $16.10$ & no \\\\", "RawNet2 & 2 & $+7.67$ & $-3.48$ & $+12.62$ & $16.10$ & no & INCONCL. & positive \\\\"),
    ("AASIST & 0 & $-0.75$ & $-1.62$ & $+1.82$ & $3.44$ & no \\\\", "AASIST$^\\dagger$ & 0 & $-0.75$ & $-1.62$ & $+1.82$ & $3.44$ & no & NO-GO & near zero \\\\"),
    ("\\caption{The speaker-cluster bootstrap interval for each run on the paired corpus.}", "\\caption{Per-run bootstrap intervals, full scale.}"),
    ("\\noindent\\textit{Note.} The matched book is the resampling unit, so the interval's width is set by the cluster count rather than the number of utterances.",
     "\\noindent\\textit{Note.} Book-level bootstrap, 2{,}000 replicates. Verdict: the pre-registered rule. Direction: negative below $-2$, near zero within $\\pm 2$, positive above $+2$ points, so a NO-GO that is additive and a NO-GO that is strongly negative read differently. $^\\dagger$Unconverged, one seed."),
    ("Why this isn't the gate. The pre-registered decision is made per run on the point estimate against a fixed threshold and the intervals are reported next to it, not in place of it. A reader can therefore conclude that the point estimates for MelCNN are reliably negative on all three seeds, and that the intervals are too wide to claim a magnitude to five points.",
     "Why this isn't the gate. The pre-registered decision is made per run on the point estimate against a fixed threshold and the intervals are reported next to it, not in place of it. A reader can therefore conclude that the point estimates for MelCNN are negative on all three seeds, that the intervals are too wide to claim a magnitude to five points, and, from Table \\ref{tab:pooled}, that three seeds cannot exclude zero for the mean."),
    # ---------------- all runs
    ("There are three groups in the table: the chapter's conclusions are based on the ten matched corpus runs,",
     "Table \\ref{tab:allruns} has three groups: the chapter's conclusions are based on the ten matched corpus runs,"),
    ("whose evaluation cell comes from a different split and whose EER therefore cannot be compared with the paired rows. Verdicts come from the pre-registered rule, recorded for the paired and gate rows, and \\texttt{---} where the pilot never carried a gate.}",
     "whose evaluation cell comes from a different split and whose EER therefore cannot be compared with the paired rows. Verdicts come from the pre-registered rule; direction uses the bands of Table \\ref{tab:intervals}. The gate/size row for seed 2 repeats gate/plain seed 2 exactly: at that seed the plain arm already held 8{,}000 utterances, so the top-up was zero and the two runs are the same run. The codec column is G.711 A-law except where marked.}"),
    # ---------------- appendix C/D text
    ("These commands run from the code that accompanies this thesis, which is available from the author on request.",
     "These commands run from the code that accompanies this thesis; Appendix \\ref{app:availability} lists what is released and where."),
]

# all-runs longtable: codec and direction columns, language wording
lt0 = src.index("\\begin{longtable}{@{}llcccccccccl@{}}")
lt1 = src.index("\\end{longtable}", lt0)
block = src[lt0:lt1]
new = block.replace("\\begin{longtable}{@{}llcccccccccl@{}}", "\\begin{longtable}{@{}llccccccccccll@{}}")
new = new.replace("\\caption{Every training run that produced an evaluation file, with its four cell EERs and three contrasts.}", "\\caption{Every evaluated training run.}")
hdr_old = "Corpus & Detector & seed & $A$ & $B$ & $C$ & $D$ & $\\Delta_{\\mathrm{acc}}$ & $\\Delta_{\\mathrm{ch}}$ & $\\Delta_{\\mathrm{int}}$ & verdict \\\\"
hdr_new = "Corpus & Detector & codec & seed & $A$ & $B$ & $C$ & $D$ & $\\Delta_{\\mathrm{lang}}$ & $\\Delta_{\\mathrm{ch}}$ & $\\Delta_{\\mathrm{int}}$ & verdict & direction \\\\"
assert new.count(hdr_old) == 2
new = new.replace(hdr_old, hdr_new)
tiny_mel2 = 0
out = []
for line in new.split("\n"):
    m = re.match(r"^(paired|gate/accent|gate/plain|gate/size|tiny) & ([^&]+) & (\d) & (.*) & \$([+-]?[\d.]+)\$ & (NO-GO|INCONCLUSIVE|GO) \\\\$", line)
    if not m:
        out.append(line)
        continue
    corpus, det, seed, mid, dint, verdict = m.groups()
    codec = "A-law"
    if corpus == "tiny" and det.startswith("MelCNN") and seed == "2":
        tiny_mel2 += 1
        codec = {1: "A-law", 2: "$\\mu$-law", 3: "Opus"}[tiny_mel2]
    v = float(dint)
    direction = "negative" if v <= -2 else ("positive" if v >= 2 else "near zero")
    corpus = corpus.replace("gate/accent", "gate/language")
    det = det.replace("AASIST", "AASIST$^\\dagger$") if det.strip() == "AASIST" else det
    verdict = verdict.replace("INCONCLUSIVE", "INCONCL.")
    out.append(f"{corpus} & {det} & {codec} & {seed} & {mid} & ${dint}$ & {verdict} & {direction} \\\\")
assert tiny_mel2 == 3, tiny_mel2
EDITS.append((block, "\n".join(out)))
