# LWTTrack

LWTTrack is a cross-modal single-object tracker. Its teacher uses the **Tri-State Reliability-Guided Temporal Prior (TriRTP)** and **Frequency-Cued Prompting (FCP)**. **Reliability-Weighted Response–Attention Distillation (RW-RAD)** transfers the teacher's knowledge to the student.

The training configurations use `MODEL.TRIRTP`, `MODEL.FCP`, and `RW_RAD` for the three methods. This release includes the main training and evaluation workflows for CMOTB.

## Environment

The reference environment uses Python 3.10, PyTorch 2.9.1, torchvision 0.24.1, and CUDA 12.8 PyTorch wheels. Run the commands from the repository root.

```bash
conda create -n lwttrack python=3.10
conda activate lwttrack
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

## Data

The CMOTB-Easy root should contain `train.txt`, `test.txt`, and `dataset/RGBNIR/`.

```bash
export CMOTB_EASY_PATH=/path/to/CMOTB-Easy
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir .
```

The setup command writes the two Git-ignored `local.py` files. Rerun it after changing the dataset paths.

## Train

Train the final teacher first, then train the student with RW-RAD. The other YAML files in `experiments/lwttrack/` supply inherited model and training settings.

```bash
python lib/train/run_training.py --script lwttrack --config lwttrack_teacher --save_dir .
python tracking/train_rw_rad.py --config lwttrack_student --save_dir .
```

## Evaluate

For CMOTB-Easy, point `CMOTB_TOOLKIT_ROOT` at a toolkit directory containing `run_evaluation.py`. The test CLI prints its internal metrics and exports the trajectories for the toolkit. Use the official MATLAB benchmark when reporting the official CMOTB scores.

```bash
export CMOTB_TOOLKIT_ROOT=/path/to/cmotb_toolkit
python tracking/test_cmotb.py lwttrack lwttrack_student --dataset_name cmotb
```

Use `lwttrack_teacher` in the same command to evaluate the teacher.

## License

See the [MIT license notice](LICENSE.txt).
