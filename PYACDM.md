# Analyzing VIC files

[PyACDM](README.md) · [Monitor](docs/monitor.md) · [Results](docs/reference.md)

Follow the [Python setup guide](docs/code.md) to start PyACDM with VIC-2D or VIC-3D MAT exports.

## Set up the analysis

1. Open PyACDM and select the MAT file of the undeformed stage as **Reference**.
2. In **Parameters**, enter the subset size used in VIC. The export contains the grid step but omits the subset size. Check the strain field and detection thresholds.
3. Select the DIC folder. Choose a separate results folder and enable **Save results**. You can also select a camera image folder and a VIC-Snap CSV for load data.

## Process the stages

For a completed experiment, choose **Process selected files** and select the deformed stages.

For a live experiment, choose **Start real time**. PyACDM waits for each file to finish writing. If acquisition outpaces analysis, the default monitor skips ahead to the newest queued stage. Enable **Process every file** to keep all stages in order. The display may then lag behind acquisition.

Check the queue for skipped or unreadable files. After an interruption, enable **Also process files already in the folder** and **Process every file** to catch up.

## Command line

Run these examples from the project root in the activated Python environment. Replace the sample paths and subset size with your own.

```powershell
# Process two stages against one reference
python -m pyacdm batch .\data\ref.mat .\data\stage01.mat .\data\stage02.mat --subset 29 -o .\results

# Process existing stages and keep watching for new files
python -m pyacdm watch .\data\ref.mat .\data --subset 29 --existing --process-all -o .\live
```

Use `--settings settings.json` to load saved parameters or `--no-save` for a trial run.
