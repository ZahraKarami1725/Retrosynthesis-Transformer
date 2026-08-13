Retrosynthesis Transformer – USPTO-50K
A single-step retrosynthesis predictor built on the USPTO-50K dataset, using a Transformer-based sequence-to-sequence model (ReactionT5) to predict the reactants needed to synthesize a given product molecule.
Live Demo: Hugging Face Spaces 
Overview
Given a product molecule (as a SMILES string), this model predicts the most likely set of reactants that could produce it in a single reaction step — a core task in computational retrosynthesis planning.
Input: Product SMILES
Output: Predicted reactant SMILES (ranked candidates)
Dataset: USPTO-50K (50,000 patented single-step reactions)
Base model: ReactionT5v2 
Method
Data preprocessing – Cleaned and canonicalized all SMILES in USPTO-50K using RDKit; extracted and deduplicated the top 400 reaction templates.
Train/val/test split – Standard USPTO-50K split, consistent with prior work for fair comparison.
Fine-tuning – 
Inference & deployment – Served via a Gradio web interface for real-time predictions.
Results
Metric
This work
ReactionT5v2 (reported)
Molecular Transformer
Top-1 accuracy
TODO
TODO
TODO
Top-3 accuracy
TODO
TODO
TODO
Top-5 accuracy
TODO
TODO
TODO
Top-10 accuracy
TODO
TODO
TODO
Note: Fill this table in with your actual evaluation numbers (see evaluate.py below). If Top-10 > 88% is your own fine-tuned result, state that explicitly here instead of leaving it ambiguous.
Evaluation was run on the standard USPTO-50K test split using top-k exact-match accuracy against ground-truth reactants.
Example Predictions
Product (SMILES)
Predicted Reactants (Top-1)
Aspirin: CC(=O)OC1=CC=CC=C1C(=O)O
TODO
Ibuprofen: CC(C)CC1=CC=C(C=C1)C(C)C(=O)O
TODO
(add one non-trivial example from real literature)
TODO
Including at least one more complex, non-textbook example (even a partial failure case) makes the results more credible and demonstrates honest, careful evaluation.
Repository Contents
Code
Installation & Usage
Bash
Then open the local Gradio link, enter a product SMILES, and click Submit to see predicted reactants.
Tech Stack
Python, RDKit, Pandas
Hugging Face Transformers
Gradio
Citation
If you use this work, please cite the underlying dataset and model:
Bibtex
License
This project is released under the MIT License. 
Author
Zahra Karami
Completed: December 2025
Feel free to star or fork this repository if you find it useful.
