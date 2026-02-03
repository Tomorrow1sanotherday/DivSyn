# DivSyn

**Setup:** Python 3.10+, PyTorch, transformers, diffusers, scikit-learn, PyYAML, tqdm. Put LLM API keys in `config/key.yaml`. Edit `config/config.yaml` for dataset and paths.

**1. Co-objects**
```bash
python script/generate_coobject/run_generate_coobject.py --input_path labels.json --output_dir out --n_objects_per_category 20
```

**2. Attributes**
```bash
python script/generate_attribute/run_generate_attribute.py --input_path coobjects.json --output_dir out --n_attributes 5 --superclass Bird
```

**3. Scene graphs**
```bash
python script/generate_scene_graph/run_generate_scene_graph.py --input_path coobjects.json --output_path scene_graphs.json --samples_per_subject 10
```

**4. Images**
```bash
python script/generate_image/run_generate_image.py --input_path scene_graphs.json --output_dir images --output_json out.json
```

**5. Evaluation**
```bash
python script/evaluate/evaluate_synthetic.py --syn_index syn_train_index.json --n_per_class 3 --results_dir results
```

Run from repo root. Use `--help` on each script for more options.
