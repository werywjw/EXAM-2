# EXAM<sup>2</sup>: Extending Audio Understanding in Multilingual and Multimodal Analysis

## Abstract

<div align="justify">
Recent large audio language models (LALMs) have achieved impressive progress in audio understanding. 
However, existing evaluations remain largely constrained to English and narrow audio domains. 
Prior benchmarks typically focus on a single audio modality, i.e., speech, sound, or music, limiting the systematic investigation into how these models generalize across diverse visual scenarios. 
In this paper, we introduce EXAM<sup>2</sup>, a benchmark for multilingual and multimodal audio understanding spanning six languages and multiple modalities, including speech, sound, music, mixed-audio settings, and visual images.
By incorporating visual information alongside heterogeneous audio inputs, EXAM<sup>2</sup> enables more realistic evaluation of scene-aware audio reasoning and cross-modal comprehension. 
EXAM<sup>2</sup> comprises 5,667 multiple-choice questions, 22,614 image instances, and 135,684 multilingual translations. 
We evaluate state-of-the-art open-source and proprietary LALMs as well as multimodal LLMs, revealing substantial performance gaps in multilingual and cross-modal understanding. 
Furthermore, we propose Gemma3n-EXAM<sup>2</sup>, a lightweight fusion-model fine-tuned on EXAM<sup>2</sup>-train, achieves up to 12.4% improvement in multilingual settings and 21.7% gains in multimodal evaluation over a strong baseline. 
</div>

## Overview

![](./data/fig1.png)

## EXAM<sup>2</sup> Benchmark Overview:

![](./data/fig2.png)

- Audio data
- Image data
- Language data

## Training Script

```
chmod +x train_all.sh
./train_all.sh 
```

## Citation

Please kindly cite if you find this repository helpful. 

```bibtex
@article{wang2026exam,
  title={EXAM $\^{} 2$: $$\backslash$underline $\{$Ex$\}$ tending $$$\backslash$underline $\{$A$\}$ udio $$ Understanding $$ in $$$\backslash$underline $\{$M$\}$ ultilingual $$ and $$$\backslash$underline $\{$M$\}$ ultimodal $$ Analysis$},
  author={Wang, Jiawen and Gao, Xiaoxue and Pang, Zi Haur and Chen, Nancy F},
  journal={arXiv preprint arXiv:2608.23758},
  year={2026}
}
```