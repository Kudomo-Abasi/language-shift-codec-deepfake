# Review 2: Chapter IV parts that need no new scores.
# Items 3 (AASIST audit), 4/11 (pooled inference), 5 (gate composition),
# 6 (t-DCF, verdict vs direction), 9 (table 12 +-), 14 (AASIST label), 19, 23.
from pathlib import Path

src = (Path(__file__).resolve().parents[2] / "paper/thesis-humanized.tex").read_text()

EDITS = []

# ---------------------------------------------------------------- instrument
old_diag = src[src.index("Why both raw-waveform models underperform, stated as a diagnosis."):src.index("\\section{Which detector performed best}")]
new_diag = r"""Why AASIST failed: an audit of the pipeline against the published recipe. The review asked whether the failure belongs to AASIST or to this pipeline. Table \ref{tab:aasistaudit} sets the pipeline's AASIST runs beside the configuration the AASIST authors released with their code \citep{jung2022aasist}. Six settings differ. The three most likely to matter are the learning rate on ASVspoof (ten times the published rate), the input scaling (the pipeline rescales every waveform to a peak of one; the published recipe feeds raw samples) and the augmentation (the pipeline adds a light RawBoost that the published AASIST recipe does not use). An earlier draft of this section blamed per-utterance standardisation. That was wrong for the waveform models: only MelCNN standardises its input, and LCNN, RawNet2 and AASIST receive the peak-scaled waveform.

\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}p{3.0cm}p{3.6cm}p{3.6cm}p{3.6cm}@{}}
\toprule
Setting & Published AASIST & This pipeline, ASVspoof & This pipeline, MLAAD \\
\midrule
Optimiser & Adam & AdamW & AdamW \\
Learning rate & $1\times10^{-4}$, cosine to $5\times10^{-6}$ per step & $1\times10^{-3}$, cosine per epoch & $1\times10^{-4}$, cosine per epoch \\
Batch, epochs & 24, 100 & 32, 100 & 64, 40 with early stopping \\
Loss & cross-entropy, class weights 0.1/0.9 & cross-entropy, class-balanced sampling & as ASVspoof \\
Input & 64{,}600 raw samples & 64{,}000 samples, peak-scaled & as ASVspoof \\
Augmentation & none & light RawBoost & none \\
Weight averaging & SWA over late epochs & none & none \\
Seeds & reported over runs & 1 & 1 \\
\midrule
Evaluation EER & $0.83\%$ & $10.50\%$ & $37.67\%$ (cell $A$) \\
\bottomrule
\end{tabular}
\caption{AASIST: published recipe against this pipeline.}
\label{tab:aasistaudit}
\end{table}

\noindent\textit{Note.} Published column from the authors' released configuration (\texttt{config/AASIST.conf} and \texttt{main.py}, clovaai/aasist), saved with this thesis's results. SWA: stochastic weight averaging.

The audit locates the difference but does not prove which setting causes it, because the run that would prove it --- AASIST retrained with the published recipe, then with one setting changed at a time --- needs a GPU that was not available for the review round. AASIST is therefore reported as an \emph{unconverged, single-seed} baseline: its best validation EER on MLAAD was 36.8\%, against 0.5--2.5\% for LCNN and MelCNN (Table \ref{tab:budgets}), and every figure marks it with a hollow symbol. The same pipeline does learn ASVspoof 2019 LA with the other detectors (Table \ref{tab:anchors}): RawNet2 reaches 4.67\%, MelCNN 6.88\% and a reduced wav2vec2 baseline 4.22\% on the evaluation split. MelCNN is therefore read beside those anchors, not beside a published AASIST number. RawNet2's weak MLAAD result (28.5\% clean EER, against 4.67\% on ASVspoof) has the same open cause; the thesis rests no claim on it.

"""
EDITS.append((old_diag, new_diag))

EDITS += [
    ("AASIST & 1 & $37.67$ & $0.693$ & $0.799$ & $46.92$ \\\\\n\\bottomrule\n\\end{tabular}\n\\caption{Seed-mean performance on the clean matched cell ($A$) and the clean shifted cell ($C$).}",
     "AASIST$^\\dagger$ & 1 & $37.67$ & $0.693$ & $0.799$ & $46.92$ \\\\\n\\bottomrule\n\\end{tabular}\n\\caption{Clean-cell performance by detector.}"),
    ("\\noindent\\textit{Note.} Lower EER and min t-DCF are better; higher AUC is better.",
     "\\noindent\\textit{Note.} Mean $\\pm$ sd over seeds. Lower EER and min t-DCF are better; higher AUC is better. $^\\dagger$Unconverged, one seed (Section \\ref{sec:instrument})."),
    ("\\includegraphics[width=0.82\\textwidth]{../figures/fig-cells-by-model.png}\n\\caption{EER in each of the four cells, mean $\\pm$ sd over seeds, by detector.}",
     "\\includegraphics[width=\\linewidth]{../figures/fig-cells-by-model.png}\n\\caption{EER per cell and detector.}"),
    ("\\noindent\\textit{Note.} The spread between detectors is larger than the spread between cells for three of the four.",
     "\\noindent\\textit{Note.} Mean $\\pm$ sd over seeds. The spread between detectors is larger than the spread between cells for three of the four. AASIST (hollow) is unconverged and ran one seed."),
    ("The answer. LCNN performs best on every clean-cell metric: 1.38\\% EER against MelCNN's 3.09\\%,",
     "The answer. Table \\ref{tab:champion} and Figure \\ref{fig:cellsbymodel} give it: LCNN performs best on every clean-cell metric, 1.38\\% EER against MelCNN's 3.09\\%,"),
]

# ---------------------------------------------------------------- four-cell tables
old_fc = src[src.index("\\section{Four-cell evaluation}"):src.index("Two main effects are visible and the channel shift dominates.")]
new_fc = r"""\section{Four-cell evaluation}

Table \ref{tab:fourcell} gives the four cells for each detector and Table \ref{tab:contrasts} the three contrasts computed from them.

\begin{table}[htbp]
\centering
\small
\begin{tabular}{@{}lccccc@{}}
\toprule
Detector & seeds & $A$ & $B$ & $C$ & $D$ \\
\midrule
MelCNN (primary) & 3 & $3.09 \pm 1.43$ & $33.91 \pm 4.88$ & $8.47 \pm 1.56$ & $29.76 \pm 1.67$ \\
LCNN & 3 & $1.38 \pm 0.46$ & $22.09 \pm 6.07$ & $6.39 \pm 1.57$ & $27.22 \pm 1.71$ \\
RawNet2 & 3 & $28.47 \pm 7.06$ & $31.89 \pm 9.91$ & $31.75 \pm 2.81$ & $40.33 \pm 2.70$ \\
AASIST$^\dagger$ & 1 & $37.67$ & $38.50$ & $46.92$ & $47.00$ \\
\bottomrule
\end{tabular}
\caption{EER (\%) in the four cells, full-scale corpus.}
\label{tab:fourcell}
\end{table}

\noindent\textit{Note.} Mean $\pm$ sample sd over seeds; G.711 A-law, 1{,}200 utterances per class per cell. $^\dagger$Unconverged, one seed.

\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Detector & $\Delta_{\mathrm{lang}}$ & $\Delta_{\mathrm{ch}}$ & $\Delta_{\mathrm{int}}$ & widest per-seed 95\% CI \\
\midrule
MelCNN (primary) & $+5.38 \pm 2.46$ & $+30.82 \pm 6.16$ & $-9.53 \pm 4.78$ & $[-23.86, +6.27]$ \\
LCNN & $+5.01 \pm 1.24$ & $+20.70 \pm 6.20$ & $+0.13 \pm 5.22$ & $[-24.02, +13.44]$ \\
RawNet2 & $+3.28 \pm 5.05$ & $+3.43 \pm 3.13$ & $+5.16 \pm 3.32$ & $[-8.29, +12.62]$ \\
AASIST$^\dagger$ & $+9.25$ & $+0.83$ & $-0.75$ & $[-1.62, +1.82]$ \\
\bottomrule
\end{tabular}
\caption{The three contrasts in EER points.}
\label{tab:contrasts}
\end{table}

\noindent\textit{Note.} Mean $\pm$ sample sd over seeds. The last column is the widest of the per-seed book-bootstrap intervals for $\Delta_{\mathrm{int}}$, not an interval for the mean; Table \ref{tab:pooled} gives intervals for the mean and Appendix A each seed's interval.

"""
EDITS.append((old_fc, new_fc))

EDITS += [
    ("Two main effects are visible and the channel shift dominates. G.711 A-law at 8 kHz costs $30.82 \\pm 6.16$ EER points on matched-accent speech ($B - A$) and $21.29$ points on shifted-accent speech ($D - C$), and it degrades every seed of both accent groups. The accent shift costs $5.38 \\pm 2.46$ points on a clean channel ($C - A$) and $-4.15$ points through the codec ($D - B$).",
     "Two main effects are visible and the channel shift dominates. G.711 A-law at 8 kHz costs $30.82 \\pm 6.16$ EER points on matched-language speech ($B - A$) and $21.29$ points on shifted-language speech ($D - C$), and it degrades every seed in both languages. The language shift costs $5.38 \\pm 2.46$ points on a clean channel ($C - A$) and $-4.15$ points through the codec ($D - B$)."),
    ("\\emph{Under the additive model these two numbers should be equal}, because they estimate the same quantity in two channel conditions, and here they are $5.4$ and $-4.1$: the accent penalty is not merely smaller through the codec, it reverses. That reversal is the interaction, and it is driven by where cell $B$ sits --- at $33.9\\%$ EER the detector has already lost most of its operating range before any accent shift is applied.",
     "\\emph{Under the additive model these two numbers should be equal}, because they estimate the same quantity in two channel conditions, and here they are $5.4$ and $-4.1$: the language penalty is not merely smaller through the codec, it reverses. That reversal is the interaction, and it is driven by where cell $B$ sits --- at $33.9\\%$ EER the detector has already lost most of its operating range before any language shift is applied."),
    ("\\includegraphics[width=0.82\\textwidth]{../figures/fig-effects-ci.png}\n\\caption{The three contrasts with their speaker-bootstrap intervals, by detector.}",
     "\\includegraphics[width=\\linewidth]{../figures/fig-effects-ci.png}\n\\caption{The three contrasts per seed, with book-bootstrap intervals.}"),
    ("\\noindent\\textit{Note.} $\\Delta_{\\mathrm{int}}$ is the contrast the thesis turns on; the leftmost panel is the channel effect that dominates it.",
     "\\noindent\\textit{Note.} One mark per seed. $\\Delta_{\\mathrm{int}}$ is the contrast the thesis turns on; Figure \\ref{fig:effectsci} shows how much the seeds disagree about it."),
    ("\\includegraphics[width=0.78\\textwidth]{../figures/fig-auc-cells.png}", "\\includegraphics[width=\\linewidth]{../figures/fig-auc-cells.png}"),
    ("A reviewer's first objection to an EER claim is that EER is one summary of a curve. It is answered by Table \\ref{tab:champion} and Figure \\ref{fig:auccells} for AUC, and Figure \\ref{fig:metricagreement} in full: across all sixteen detector--cell pairs, EER and AUC follow one monotone curve; and AUC orders the four detectors identically to EER in \\emph{every} cell. For the primary detector, the AUC drop from cell $A$ to cell $B$ ($0.996$ to $0.688$) is the same collapse the EER reports, and the min t-DCF moves from $0.240$ to $0.870$.",
     "A reviewer's first objection to an EER claim is that EER is one summary of a curve. It is answered by Table \\ref{tab:champion} and Figure \\ref{fig:auccells} for AUC, and Figure \\ref{fig:metricagreement} in full: across all sixteen detector--cell pairs, EER and AUC follow one monotone curve; and AUC orders the four detectors identically to EER in \\emph{every} cell. For the primary detector, the AUC drop from cell $A$ to cell $B$ ($0.996$ to $0.735$) is the same collapse the EER reports, and the corrected min t-DCF moves from $0.240$ to $0.946$."),
    ("\\includegraphics[width=0.78\\textwidth]{../figures/fig-metric-agreement.png}", "\\includegraphics[width=\\linewidth]{../figures/fig-metric-agreement.png}"),
    ("min t-DCF does not agree everywhere, and that is reported rather than smoothed. The third metric is asymmetric by construction (it prices a missed spoof and a rejected bona fide utterance differently) and it reproduces the EER ordering only in cells $A$ and $C$. In cell $B$ it ranks AASIST first and MelCNN last, and in cell $D$ it ranks RawNet2 last, both exact reversals of the EER order (Appendix A). The inversions occur where detectors sit near chance: at a false-alarm rate the metric tolerates, a detector that answers ``bona fide'' almost always looks cheap, and the cost asymmetry rewards it. min t-DCF is therefore reported as a secondary metric and is never used for ordering or for the gate, as the pre-registration states.",
     "min t-DCF, once corrected (Section \\ref{sec:metricsdef}), agrees with the EER ordering in cells $A$, $C$ and $D$ and disagrees in cell $B$ only, where it ranks AASIST first ($0.830$) ahead of LCNN ($0.914$), MelCNN ($0.946$) and RawNet2 ($0.948$). The metric prices a bona fide utterance flagged as spoof at 190 times a missed spoof, so near chance a detector that rarely flags anything looks cheap. Six of the sixteen corrected values are at or within $0.05$ of 1, the cost of accepting every utterance: after the codec, at this cost ratio, no detector does much better than having no detector. min t-DCF stays a secondary metric and is never used for ordering or for the gate, as the pre-registration states."),
]

# ---------------------------------------------------------------- gate outcome, pooled inference
EDITS += [
    ("NO-GO, sign against H1. The pre-registered rule returns \\textbf{NO-GO} on all three MelCNN seeds: $\\Delta_{\\mathrm{int}} = -14.88$, $-5.67$ and $-8.04$ points. The seed-mean interaction is $\\Delta_{\\mathrm{int}} = -9.53 \\pm 4.78$ points. Two of the three speaker-bootstrap 95\\% intervals exclude zero ($[-19.07, -2.09]$ and $[-12.09, -2.26]$), while the second seed's is $[-23.86, +6.27]$. Across these three seeds the sign holds but the magnitude does not: the negative interaction exceeds the 5-point GO threshold, in the opposite direction, for which the rule has no category. Figure \\ref{fig:seedspread} plots the three per-seed values the sentence rests on.",
     "NO-GO, sign against H1. The pre-registered rule returns \\textbf{NO-GO} on all three MelCNN seeds: $\\Delta_{\\mathrm{int}} = -14.88$, $-5.67$ and $-8.04$ points. The seed-mean interaction is $\\Delta_{\\mathrm{int}} = -9.53 \\pm 4.78$ points. Two of the three book-bootstrap 95\\% intervals exclude zero ($[-19.07, -2.09]$ and $[-12.09, -2.26]$), while the second seed's is $[-23.86, +6.27]$. Figure \\ref{fig:seedspread} plots the three per-seed values. The verdict and the direction are separate facts and are reported separately: the verdict is NO-GO, and the direction is negative (sub-additive). The rule has no category for a large negative interaction, so NO-GO here does not mean additive."),
    ("The direction is sub-additive and not additive. The pre-registered rule reduces all values under 2.0 points to one NO-GO verdict, combining two different worlds: $\\Delta_{\\mathrm{int}} \\approx 0$, where the shifts are additive, and $\\Delta_{\\mathrm{int}} < 0$, where the codec \\emph{masks} part of the accent degradation. The full-scale point estimate is firmly in the second world and, unlike the pilot, its interval excludes zero on two of three seeds. The pre-registered verdict is reported verbatim above; what the rule does not say is that the interaction points the opposite way to H1, and on this corpus it is negative on all three seeds of the primary detector. The reduced-scale checks in the section ``Checks requested at review'' show that the sign does not survive a change of split or training direction, so it is a finding about this corpus and detector rather than a general one.",
     "The direction is sub-additive on every seed, but the evidence for it is weaker than two intervals out of three suggest. The pre-registered rule reduces all values under 2.0 points to one NO-GO verdict, combining two different worlds: $\\Delta_{\\mathrm{int}} \\approx 0$, where the shifts are additive, and $\\Delta_{\\mathrm{int}} < 0$, where the codec \\emph{masks} part of the language degradation. Each seed's interval treats that seed's model as fixed; the spread between seeds is a second source of uncertainty that no single interval contains. Section \\ref{sec:inference} combines both, and with three seeds the interval for the mean covers zero. The reduced-scale checks (Section \\ref{sec:reviewchecks}) add that the sign does not survive a change of split or training direction. The negative interaction is therefore a measurement on this corpus and detector, not a general property."),
    ("Why negative: saturation, not masking. At $\\Delta_{\\mathrm{ch}} = 30.8$ points, cell $B$ sits at $33.9\\%$ EER --- barely better than the $50\\%$ of a coin flip. There is little left for the accent shift to cost. The mechanism is therefore a ceiling rather than informational masking. The detector has already lost most of its discriminative range on the clean channel, so the accent cue that compression would otherwise destroy is no longer in use.",
     "Why negative: saturation, not masking. At $\\Delta_{\\mathrm{ch}} = 30.8$ points, cell $B$ sits at $33.9\\%$ EER, much nearer the $50\\%$ of a coin flip than the $3.1\\%$ of cell $A$. There is little left for the language shift to cost. The mechanism is therefore a ceiling rather than informational masking: once the codec has taken most of the detector's discriminative range, the language cue that compression would otherwise destroy is no longer in use."),
    ("\\includegraphics[width=0.78\\textwidth]{../figures/fig-seed-spread.png}", "\\includegraphics[width=\\linewidth]{../figures/fig-seed-spread.png}"),
]

POOLED = r"""
\section{Uncertainty across seeds and books}
\label{sec:inference}

The intervals above are per seed: each resamples the test books while holding one trained model fixed. The review asked for an estimate that also carries the variation between seeds, and for control over the three detectors being tested at once. Table \ref{tab:pooled} gives three answers, from most to least conservative.

\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Detector & mean $\Delta_{\mathrm{int}}$ & across-seed 95\% CI & pooled 95\% CI & Holm $p$ \\
\midrule
MelCNN & $-9.53$ & $[-21.40, +2.35]$ & $[-13.94, -5.17]$ & $<0.001$ \\
LCNN & $+0.13$ & $[-12.84, +13.09]$ & $[-2.22, +7.29]$ & $0.30$ \\
RawNet2 & $+5.16$ & $[-3.10, +13.42]$ & $[+1.62, +10.18]$ & $0.014$ \\
\bottomrule
\end{tabular}
\caption{Interaction pooled over three seeds.}
\label{tab:pooled}
\end{table}

\noindent\textit{Note.} Across-seed: $t$ interval on the three seed values ($2$ degrees of freedom). Pooled: random-effects (DerSimonian--Laird) combination of the three seeds, each weighted by the variance implied by its book-bootstrap interval (width$/3.92$). Holm: the pooled test of $\Delta_{\mathrm{int}} = 0$, adjusted across the three detectors. AASIST ran one seed and is not pooled.

The across-seed interval is the honest one for a claim about the detector rather than about three particular trained models, and it covers zero for all three detectors. The pooled interval is narrower because the three seeds of each detector happen to agree with one another more closely than their bootstrap widths would predict (heterogeneity $I^2$ of $6\%$, $0\%$ and $0\%$), so the random-effects step adds almost nothing; with three seeds that agreement is itself poorly estimated, and the pooled interval should be read as a lower bound on the real uncertainty. Read together: the sign of MelCNN's interaction is consistent across seeds and books, but three seeds cannot rule out zero, and nothing in the table supports a magnitude to the five-point scale the rule uses.

A second check works at the level of the books rather than the seeds. On the reduced corpus, a permutation test shuffles which test books count as matched and which as shifted, and a nested bootstrap resamples seeds and then books within each seed; both use the full-scale checkpoints and are reported with the reduced-scale results in Section \ref{sec:codecstab}.

"""
EDITS.append(("Why the interval is still wide. The resampling unit is the speaker proxy,",
              POOLED.strip() + "\n\nWhy the interval is still wide. The resampling unit is the speaker proxy,"))

# ---------------------------------------------------------------- secondary gate
old_gate = src[src.index("\\section{The secondary gate: does training on the shifted accent help?}"):src.index("\\begin{table}[htbp]\n\\centering\n\\small\n\\begin{tabular}{@{}lrlccc@{}}")]
new_gate = r"""\section{The secondary gate: does training on the shifted language help?}
\label{sec:gate2}

Design. The pre-registered gate asks whether training on the shifted language buys back EER on shifted-language speech, against a fixed threshold of $3.0$ points. The German books are split 80/20 \emph{by book}; the held-out 20\% is the evaluation cell in every arm. The control arm (\texttt{gate\_plain}) trains on English only, and the treated arm (the language arm, \texttt{accent} in the code) trains on English and on the other 80\% of the German books. Nine runs: three arms $\times$ three seeds, MelCNN, G.711 A-law, the primary's hyperparameters. The main four-cell result is untouched --- it holds every German book out, and these runs are tagged separately so the two are never averaged.

The third arm. Because the treated arm could train on more utterances, a third arm (\texttt{size\_match}) keeps the control English-only and tops it up, from the same fit books, to the language arm's total of 8{,}000. The English bona fide pool is exhausted by the cap, so the top-up is English spoof: 205, 441 and 0 utterances for seeds 0, 1 and 2. At seed 2 the plain arm is already at 8{,}000, the top-up is zero, the two training sets are identical, and so are the two runs (cell $A$ 2.42\%, cell $C$ 12.02\% in both): an internal check that the arm is inert when the sizes already match.

What each arm actually trained on. Table \ref{tab:gatecomp} gives the exact counts, rebuilt from the manifest and checked against each run's own split record. It corrects an earlier statement of this thesis: the language arm does not add German bona fide audio on top of the English data. It is capped at 4{,}000 utterances per class like the others, so it \emph{replaces} part of the English data with German data of both classes --- 777--960 German bona fide utterances, and 2{,}089--2{,}361 German spoofs, more than half its spoof class. No book and no utterance is shared between any arm's training set and the held-out cell.

\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llccccc@{}}
\toprule
Arm & seed & EN bona & DE bona & EN spoof & DE spoof & bona share \\
\midrule
plain & 0 / 1 / 2 & 3{,}795 / 3{,}559 / 4{,}000 & 0 & 4{,}000 & 0 & 48.7 / 47.1 / 50.0\% \\
size match & 0 / 1 / 2 & 3{,}795 / 3{,}559 / 4{,}000 & 0 & 4{,}205 / 4{,}441 / 4{,}000 & 0 & 47.4 / 44.5 / 50.0\% \\
language & 0 & 3{,}126 & 874 & 1{,}759 & 2{,}241 & 50.0\% \\
language & 1 & 3{,}040 & 960 & 1{,}639 & 2{,}361 & 50.0\% \\
language & 2 & 3{,}223 & 777 & 1{,}911 & 2{,}089 & 50.0\% \\
\midrule
held-out cell & 0 / 1 / 2 & 0 & 243 / 197 / 349 & 0 & 1{,}200 & 41 / 42 / 41 books \\
\bottomrule
\end{tabular}
\caption{Training composition of the three gate arms.}
\label{tab:gatecomp}
\end{table}

\noindent\textit{Note.} Utterance counts; EN English, DE German. Every training set holds 50 English books. Rebuilt by \texttt{scripts/review2/composition.py}, which stops if any rebuilt split differs from the run's recorded one.

Two consequences follow. The gate compares ``trained partly on German, both classes'' with ``trained on English only, at the same size''; it cannot say whether the gain comes from German bona fide speech, from German spoofs of the same twelve generators, or from both. And the held-out cell is unbalanced, with 197--349 bona fide utterances against 1{,}200 spoofs, so the bona fide side of its EER rests on few utterances from 41--42 books.

"""
EDITS.append((old_gate, new_gate))

EDITS += [
    ("accent & 3 & $2.17$ -- $2.25$ & $4.30$ & $3.75$ & $1.66$, $2.64$, $8.59$ \\\\", "language & 3 & $2.17$ -- $3.32$ & $4.30$ & $3.75$ & $1.66$, $2.64$, $8.59$ \\\\"),
    ("\\caption{The three gate arms on the complete corpus.}", "\\caption{Gate results by arm.}"),
    ("Result. Cell $C$ EER is $8.81 \\pm 3.39$ for the control, $9.19 \\pm 2.58$ for the size-matched control and $4.30 \\pm 3.75$ for the treated arm. The gate contrast is $4.51$ points, and per seed it is $3.60$, $6.51$ and $3.43$ --- every seed clears the $3.0$-point threshold on its own. The size-matched contrast is $0.38$ points: giving the control the same amount of extra \\emph{English} data buys nothing. The accent arm beats the size-matched control by $4.90$ points. Against the $3.0$-point threshold the gate \\textbf{passes}.",
     "Result. Table \\ref{tab:gate} gives the outcome. Cell $C$ EER is $8.81 \\pm 3.39$ for the control, $9.19 \\pm 2.58$ for the size-matched control and $4.30 \\pm 3.75$ for the treated arm. The gate contrast is $4.51$ points, and per seed it is $3.60$, $6.51$ and $3.43$ --- every seed clears the $3.0$-point threshold on its own. The size-matched contrast is $0.38$ points: giving the control the same amount of extra \\emph{English} data buys nothing. The language arm beats the size-matched control by $4.90$ points. Against the $3.0$-point threshold the gate \\textbf{passes}."),
    ("What the pass means. It is the effect of the accent data, not of training volume: the two controls train on the same total as the treated arm (8{,}000 utterances each) and sit within $0.4$ points of one another, while the treated arm gains $4.5$--$4.9$. Two limits stay attached to the number. The composition still differs (the treated arm's bona fide class is a mix of English and German audio while the controls' is English only, 47--50\\% bona fide), so it is a comparison of ``trained on the shifted accent'' against ``trained on English data of the same size'', but not a claim that any German audio at all would help. And the held-out cell is 41--42 German books, the same cluster-count problem that limits the main result, so the seed spread ($1.7$ points here) understates the interval that matters.",
     "What the pass means. It is the effect of the German data, not of training volume: the size-matched control trains on the same total as the treated arm and sits within $0.4$ points of the plain control, while the treated arm gains $4.5$--$4.9$. The claim is bounded by Table \\ref{tab:gatecomp}: the treated arm differs from the controls in language \\emph{and} in class mix within each language, so the result supports ``training data in the shifted language helps'' and nothing narrower. A reduced-scale rerun that equalises the class balance of the two arms keeps the gain (Section \\ref{sec:reviewchecks}). The held-out cell is 41--42 German books, the same cluster-count problem that limits the main result, so the seed spread understates the interval that matters."),
]

# ---------------------------------------------------------------- headroom, AASIST, curves
EDITS += [
    ("\\includegraphics[width=0.74\\textwidth]{../figures/fig-headroom.png}", "\\includegraphics[width=0.95\\linewidth]{../figures/fig-headroom.png}"),
    ("which is what the ceiling explanation predicts: the more operating range the codec takes, the less the accent shift can still cost.",
     "which is what the ceiling explanation predicts: the more operating range the codec takes, the less the language shift can still cost. Figure \\ref{fig:headroom} plots the relation run by run."),
    ("This statement is weaker than ``accent and channel interact'', and it is the one the data support.",
     "This statement is weaker than ``language and channel interact'', and it is the one the data support."),
    ("AASIST weighs nothing. Its $\\Delta_{\\mathrm{int}} = -0.75$ points is the interaction of a detector operating at chance (37.7--47.0\\% EER in every cell) and is not evidence either way.",
     "AASIST weighs nothing. It is an unconverged single-seed baseline (Section \\ref{sec:instrument}), and its $\\Delta_{\\mathrm{int}} = -0.75$ points is the interaction of a detector near chance (37.7--47.0\\% EER in every cell), not evidence either way."),
    ("\\includegraphics[width=0.82\\textwidth]{../figures/fig-training-curves.png}\n\\caption{Validation EER per epoch.}",
     "\\includegraphics[width=\\linewidth]{../figures/fig-training-curves.png}\n\\caption{Validation EER per epoch, full-scale runs.}"),
    ("\\noindent\\textit{Note.} The curves are what the instrument check reads: a detector whose validation EER plateaus near chance cannot carry an interaction claim, whatever its test cells later report.",
     "\\noindent\\textit{Note.} One line per seed. AASIST never falls below 36.8\\%: it is labelled unconverged throughout. Epoch budgets are in Table \\ref{tab:budgets}."),
]

# ---------------------------------------------------------------- review checks (language wording), demo
EDITS += [
    ("Gate at a matched cap & 2 arms $\\times$ 3 seeds & Accent arm better on cell $C$ by $6.20$, $5.12$ and $3.30$ points; $\\Delta_{\\mathrm{int}}$ NO-GO in all six runs \\\\",
     "Gate at a matched cap & 2 arms $\\times$ 3 seeds & Language arm better on cell $C$ by $6.20$, $5.12$ and $3.30$ points; $\\Delta_{\\mathrm{int}}$ NO-GO in all six runs \\\\"),
    ("Reverse direction (trained on German) & 3 seeds & $\\Delta_{\\mathrm{int}}$ $+2.55$, $+3.28$, $-4.54$; $\\Delta_{\\mathrm{acc}}$ negative on every seed \\\\",
     "Reverse direction (trained on German) & 3 seeds & $\\Delta_{\\mathrm{int}}$ $+2.55$, $+3.28$, $-4.54$; $\\Delta_{\\mathrm{lang}}$ negative on every seed \\\\"),
    ("$d'$ in place of EER & 1 checkpoint, 2 splits & Accent cost $1.97$ and $1.81$ on a clean channel;",
     "$d'$ in place of EER & 1 checkpoint, 2 splits & Language cost $1.97$ and $1.81$ on a clean channel;"),
    ("\\caption{The review-requested checks, run at reduced scale.}", "\\caption{First-review checks at reduced scale.}"),
    ("Trained in reverse, on German and tested on English, the interaction is positive on two seeds and negative on the third, and the accent effect also turns negative: English, the unseen language, is easier than German on every seed. That points to a difficulty gap between the two corpora that the forward design cannot separate from the accent shift.",
     "Trained in reverse, on German and tested on English, the interaction is positive on two seeds and negative on the third, and the language effect also turns negative: English, the unseen language, is easier than German on every seed. That points to a difficulty gap between the two halves of the corpus that the forward design cannot separate from the language shift; the acoustic audit in Section \\ref{sec:acoustic} measures part of it."),
    ("Measured in $d'$ rather than EER, the accent shift costs less discriminability through the codec than on a clean channel on both splits;",
     "Measured in $d'$ rather than EER, the language shift costs less discriminability through the codec than on a clean channel on both splits;"),
    ("so it is not claimed as a general property of accent and channel.", "so it is not claimed as a general property of language and channel."),
    ("Figure \\ref{fig:demo-movement} draws the per-utterance movement; four true bona-fide recordings cross $0.5$ once the channel is added.",
     "Figure \\ref{fig:demo-movement} draws the per-utterance movement; four true bona-fide recordings cross $0.5$ once the channel is added. The $0.5$ line is not a calibrated threshold: the detector's scores are uncalibrated probabilities, and Section \\ref{sec:calibration} shows that no single threshold chosen on clean speech survives the codec. The crossings illustrate the shift in scores, not an operating point."),
    ("\\includegraphics[width=0.84\\textwidth]{../figures/fig-demo-movement.pdf}", "\\includegraphics[width=0.85\\linewidth]{../figures/fig-demo-movement.pdf}"),
    ("Green lines are true bona-fide speech and navy lines true spoof; four green lines cross $0.5$, so four real recordings are reported as synthetic once the channel is added.",
     "Green lines are true bona-fide speech and navy lines true spoof; four green lines cross $0.5$, an uncalibrated reference line rather than a decision threshold."),
]
