# Local AI Data Augmentation Studio

Compose and replay image transforms on CPU. Inspect aligned annotations and run a separate MNIST classification experiment.

## Windows 10/11 x64

Extract the entire ZIP to a short writable path such as C:\Studios\Augmentation. Compare Get-FileHash -Algorithm SHA256 with SHA256SUMS.txt before launching LocalAIDataAugmentationStudio.exe. Keep the console open. Use Exit in the browser to stop the local service. Reopen saved sessions from the top menu. Open exports shows the private local directory. Use a separate directory for each installation.

The embedded Python 3.12 CPU build needs no Python or Node installation. A Microsoft Visual C++ x64 runtime may be required. First use of MNIST downloads about 11 MB from the Keras mirror. Subsequent experiments run offline. The SHA-256 check covers the complete archive. Custom folders need no download. Run only one session per directory.

## Source and packaging

Use 64-bit Python 3.12 in an isolated environment.

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python test.py
python app.py
```

For a portable build extract the official Python 3.12.10 Windows x64 embedded runtime into a clean directory, enable import site in python312._pth and install the pinned dependencies under Lib/site-packages with pip --target. Use a machine with .NET Framework 4.x csc.exe.

```powershell
python build.py C:\build\runtime studio.zip
Get-FileHash studio.zip
# After extraction
.\LocalAIDataAugmentationStudio.exe --test
```

The frontend is static HTML, CSS and JavaScript served from memory on loopback. A single worker writes each run into a numbered directory. Stop is cooperative. Keep the browser open until completion. See [security](SECURITY.md) and [notices](THIRD_PARTY.md).

![Live application](screen.png)

## Workflow

```mermaid
graph LR
 Files --> Hash --> Split --> Resize --> Transform --> Validate --> Export
 Transform --> Preview
 Policy --> MNIST --> Softmax --> Scores
```

Start with an empty folder field for MNIST or supply a dataset root. Put images under images/ with matching labels/name.txt and masks/name.png, or use class folders. CSV labels use labels.csv with file,label relative to images/. COCO annotations.json expects file_name relative to images/, numeric IDs and a box or a single polygon per instance. Reject RLE and multipart polygons. YOLO rows use a numeric class followed by normalized center x, y, width, height or normalized polygon pairs. Use simple convex polygons. Masks must be aligned 1-bit, palette or L images. Enable Require labels for detection. Avoid mixing formats.

Drag cards to reorder. Each operation has probability and a uniform severity interval within [0,1]. Rotation uses up to 90 degrees with random sign. Use low severity for digits. Save and reopen pipeline JSON. Apply regenerates the batch and shows the first training pair. The first eight SHA-256 digits modulo ten reserve buckets zero and one for validation and test. Exact RGB duplicates are skipped. Keep your established test split separate. Every split is resized to a square. Only training gets random changes. Copies sets the maximum variants per source. Combine it with the training class cap to limit overrepresented classes.

Coordinates follow homogeneous transforms on the unit square. Pillow receives the inverse pixel mapping. Masks use nearest neighbor. Clip polygons at each edge, filter by visible fraction and area, then enclose transformed box corners at export. Photometric transforms leave labels untouched. Occlusion does not relabel objects. Check manifest.csv for source IDs, draws and quality statistics. PNG files use split prefixes. YOLO labels and COCO are both emitted. The manifest retains classification labels. Read the quality report before reuse.

The optional comparison always trains on MNIST independently of the folder. The same 1,600 examples and 200 SGD steps train three linear softmax models. Augmented arms alternate clean and transformed epochs. The Basic policy uses mild rotation and brightness. The Selected policy optionally mixes soft targets by actual pixel fraction. Validation uses 500 disjoint training examples. The first 1,000 official test images and a fixed Gaussian perturbation (sigma 0.26) are evaluated after training. Do not use these results for tuning. Run benchmark.py to reproduce the recorded experiment.

[Measured results and limitations](DEVELOPMENT_STATUS.md)

