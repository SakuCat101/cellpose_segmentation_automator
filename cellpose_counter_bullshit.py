"""
Cellpose Cell Counter
---------------------
Counts cells in all images within a selected folder using Cellpose masking.

Requirements:
    pip install cellpose numpy pillow tqdm matplotlib

Usage:
    python cellpose_counter.py
"""

import os
import sys
import glob
import argparse
import numpy as np
from pathlib import Path

# ── GUI (Tkinter) ──────────────────────────────────────────────────
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    HAS_TK = True
except ImportError:
    HAS_TK = False

# ── Imaging helpers ─────────────────────────────────────────────────────────
try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required.  Run:  pip install pillow")

try:
    import matplotlib
    matplotlib.use("Agg")          # headless backend – safe everywhere
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ── Cellpose ─────────────────────────────────────────────────────────────────
#imports cellpose models
try:
    from cellpose import models, io
except ImportError:
    sys.exit(
        "Cellpose is not installed.\n"
        "Install it with:  pip install cellpose\n"
        "GPU support:       pip install cellpose[torch]"
    )

# Cellpose v4 SAM uses cpsam
def load_cellpose_model(model_type: str, gpu: bool = True):
    # Auto-detect GPU availability
    try:
        import torch
        use_gpu = gpu and torch.cuda.is_available()
        if use_gpu:
            print(f"  GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            print("No GPU detected, falling back to CPU")
    except ImportError:
        use_gpu = False
        print("PyTorch not found, using CPU")

    if hasattr(models, "CellposeModel"):
        return models.CellposeModel(model_type=model_type, gpu=use_gpu)
    elif hasattr(models, "Cellpose"):
        return models.Cellpose(model_type=model_type, gpu=use_gpu)
    else:
        raise RuntimeError("Could not find a compatible Cellpose model class.")

# ─────────────────────────────────────────────────────────────────────────────
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# ── Core logic ───────────────────────────────────────────────────────────────

def load_image_as_array(path: str) -> np.ndarray:
    """Load any supported image and return an RGB/grayscale numpy array."""
    img = Image.open(path)
    if img.mode not in ("RGB", "L", "I;16"):
        img = img.convert("RGB")
    return np.array(img)


def count_cells_in_image(
    img: np.ndarray,
    model,
    diameter: float = 30.0,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
) -> tuple[np.ndarray, int]:
    """
    Run Cellpose on a single image.

    Returns
    -------
    masks : np.ndarray  –  integer label array (0 = background)
    n_cells : int       –  number of detected cells
    """


    results = model.eval(
        img,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
    )
    masks = results[0]
    n_cells = int(masks.max())
    return masks, n_cells


def save_overlay(img: np.ndarray, masks: np.ndarray, out_path: str, n_cells: int):
    """Save a side-by-side original + segmentation overlay."""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0d0d0d")
    fig.suptitle(
        f"Detected cells: {n_cells}",
        color="white",
        fontsize=14,
        fontweight="bold",
    )

    # Original
    axes[0].set_title("Original", color="#aaaaaa", fontsize=11)
    axes[0].imshow(img, cmap="gray" if img.ndim == 2 else None)
    axes[0].axis("off")

    # Overlay
    axes[1].set_title("Segmentation", color="#aaaaaa", fontsize=11)
    axes[1].imshow(img, cmap="gray" if img.ndim == 2 else None)
    # colour each mask with a random hue
    colored = np.zeros((*masks.shape, 4), dtype=np.float32)
    rng = np.random.default_rng(42)
    for cell_id in range(1, n_cells + 1):
        color = rng.uniform(0.3, 1.0, size=3)
        colored[masks == cell_id] = [*color, 0.55]
    axes[1].imshow(colored)
    axes[1].axis("off")

    for ax in axes:
        ax.set_facecolor("#0d0d0d")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def process_folder(
    folder: str,
    model_type: str = "cyto3",
    diameter: float = 30.0,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    save_overlays: bool = True,
    progress_callback=None,
) -> list[dict]:
    """
    Process every supported image in `folder`.

    Returns a list of dicts: [{"file": ..., "n_cells": ..., "overlay": ...}, ...]
    """
    image_paths = sorted(
        p for p in Path(folder).iterdir()
        if p.suffix.lower() in SUPPORTED_EXTS
    )

    if not image_paths:
        raise FileNotFoundError(f"No supported images found in: {folder}")

    print(f"\n[Cellpose] Loading model '{model_type}' …")
    model = load_cellpose_model(model_type)

    overlay_dir = Path(folder) / "cellpose_overlays"
    if save_overlays and HAS_MPL:
        overlay_dir.mkdir(exist_ok=True)

    results = []
    total = len(image_paths)

    for idx, img_path in enumerate(image_paths, start=1):
        print(f"\n  [{idx}/{total}]  {img_path.name}", flush=True)
        try:
            print(f"    -> loading image...", flush=True)
            img = load_image_as_array(str(img_path))
            print(f"    -> size: {img.shape}, running Cellpose (may take a minute)...", flush=True)
            masks, n_cells = count_cells_in_image(
                img, model,
                diameter=diameter,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
            )
            print(f"    -> done! {n_cells} cells found", flush=True)
            overlay_path = ""
            if save_overlays:
                if not HAS_MPL:
                    print(f"    -> WARNING: matplotlib not available, skipping overlay", flush=True)
                else:
                    try:
                        print(f"    -> saving overlay...", flush=True)
                        overlay_path = str(overlay_dir / (img_path.stem + "_overlay.png"))
                        save_overlay(img, masks, overlay_path, n_cells)
                        print(f"    -> overlay saved: {overlay_path}", flush=True)
                    except Exception as ov_exc:
                        print(f"    -> overlay ERROR: {ov_exc}", flush=True)

            results.append({"file": img_path.name, "n_cells": n_cells, "overlay": overlay_path})

        except Exception as exc:
            print(f"ERROR – {exc}")
            results.append({"file": img_path.name, "n_cells": -1, "overlay": "", "error": str(exc)})

        if progress_callback:
            progress_callback(idx, total)

    return results


def write_csv(results: list[dict], folder: str):
    """Write a simple CSV summary."""
    out_csv = Path(folder) / "cell_counts.csv"
    with open(out_csv, "w") as fh:
        fh.write("filename,cell_count\n")
        for r in results:
            fh.write(f"{r['file']},{r['n_cells']}\n")
    print(f"\n[✓] Results saved to: {out_csv}")
    return str(out_csv)


# ── Tkinter GUI ───────────────────────────────────────────────────────────────

def launch_gui():
    root = tk.Tk()
    root.title("Cellpose Cell Counter")
    root.resizable(False, False)
    root.configure(bg="#111827")

    FONT_H  = ("Helvetica", 13, "bold")
    FONT_B  = ("Helvetica", 11)
    FONT_SM = ("Helvetica", 9)
    BG      = "#111827"
    FG      = "#f9fafb"
    ACC     = "#6ee7b7"   # mint green
    BTN_BG  = "#1f2937"
    BTN_ACT = "#374151"

    # ── Title ──
    tk.Label(root, text="Cellpose",
             font=("Helvetica", 16, "bold"), bg=BG, fg=ACC).grid(
        row=0, column=0, columnspan=3, pady=(18, 4), padx=20)
    tk.Label(root, text="Segment and count cells across an entire image folder",
             font=FONT_SM, bg=BG, fg="#9ca3af").grid(row=1, column=0, columnspan=3, pady=(0, 12))

    # ── Folder picker ──
    tk.Label(root, text="Image Folder:", font=FONT_B, bg=BG, fg=FG).grid(
        row=2, column=0, sticky="e", padx=(20, 6), pady=4)
    folder_var = tk.StringVar()
    tk.Entry(root, textvariable=folder_var, width=38, font=FONT_SM,
             bg=BTN_BG, fg=FG, insertbackground=FG, relief="flat").grid(
        row=2, column=1, pady=4)
    def browse():
        d = filedialog.askdirectory(title="Select image folder")
        if d:
            folder_var.set(d)
    tk.Button(root, text="Browse", font=FONT_SM, bg=ACC, fg="#111827",
              activebackground="#34d399", relief="flat", padx=8,
              command=browse).grid(row=2, column=2, padx=(6, 20), pady=4)

    # ── Parameters ──
    params_frame = tk.LabelFrame(root, text=" Parameters ", font=FONT_SM,
                                  bg=BG, fg="#6b7280", bd=1, relief="groove")
    params_frame.grid(row=3, column=0, columnspan=3, padx=20, pady=8, sticky="ew")

    def lbl(text, row, col):
        tk.Label(params_frame, text=text, font=FONT_SM, bg=BG, fg=FG).grid(
            row=row, column=col, sticky="e", padx=(12, 4), pady=3)

    def ent(default, row, col, width=10):
        v = tk.StringVar(value=str(default))
        e = tk.Entry(params_frame, textvariable=v, width=width, font=FONT_SM,
                     bg=BTN_BG, fg=FG, insertbackground=FG, relief="flat")
        e.grid(row=row, column=col, padx=(0, 12), pady=3)
        return v

    model_choices = ["cyto3", "cyto2", "cyto", "nuclei"]
    lbl("Model:", 0, 0)
    model_var = tk.StringVar(value="cyto3")
    tk.OptionMenu(params_frame, model_var, *model_choices).configure(
        bg=BTN_BG, fg=FG, activebackground=BTN_ACT, relief="flat", font=FONT_SM)
    om = tk.OptionMenu(params_frame, model_var, *model_choices)
    om.configure(bg=BTN_BG, fg=FG, activebackground=BTN_ACT, relief="flat", font=FONT_SM)
    om.grid(row=0, column=1, sticky="w", pady=3)

    lbl("Cell diameter (px):", 1, 0); diam_var   = ent(30,   1, 1)
    lbl("Flow threshold:",     1, 2); flow_var   = ent(0.4,  1, 3)
    lbl("Cell prob threshold:",2, 0); prob_var   = ent(0.0,  2, 1)
    overlay_var = tk.BooleanVar(value=True)
    tk.Checkbutton(params_frame, text="Save overlay images", variable=overlay_var,
                   bg=BG, fg=FG, selectcolor=BTN_BG, activebackground=BG,
                   font=FONT_SM).grid(row=2, column=2, columnspan=2, sticky="w")

    # ── Progress & log ──
    progress = ttk.Progressbar(root, length=400, mode="determinate")
    progress.grid(row=4, column=0, columnspan=3, padx=20, pady=(8, 2))

    log_box = tk.Text(root, height=8, width=56, font=("Courier", 9),
                      bg="#0d1117", fg="#c9d1d9", relief="flat", state="disabled")
    log_box.grid(row=5, column=0, columnspan=3, padx=20, pady=4)

    def log(msg):
        log_box.configure(state="normal")
        log_box.insert("end", msg + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")
        root.update_idletasks()

    # ── Run button ──
    def run():
        folder = folder_var.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showerror("Error", "Please select a valid folder.")
            return
        try:
            diameter = float(diam_var.get())
            flow_thr = float(flow_var.get())
            prob_thr = float(prob_var.get())
        except ValueError:
            messagebox.showerror("Error", "Parameters must be numbers.")
            return

        run_btn.configure(state="disabled")
        log_box.configure(state="normal"); log_box.delete("1.0", "end"); log_box.configure(state="disabled")
        progress["value"] = 0

        def on_progress(done, total):
            progress["value"] = done / total * 100

        log(f"Folder : {folder}")
        log(f"Model  : {model_var.get()}   diameter={diameter}")

        try:
            results = process_folder(
                folder,
                model_type    = model_var.get(),
                diameter      = diameter,
                flow_threshold= flow_thr,
                cellprob_threshold=prob_thr,
                save_overlays = overlay_var.get(),
                progress_callback=on_progress,
            )
            csv_path = write_csv(results, folder)
            total_cells = sum(r["n_cells"] for r in results if r["n_cells"] >= 0)
            log("\n──── Results ────")
            for r in results:
                status = f"{r['n_cells']} cells" if r["n_cells"] >= 0 else f"ERROR: {r.get('error','')}"
                log(f"  {r['file']:<30}  {status}")
            log(f"\nTotal cells across all images: {total_cells}")
            log(f"CSV saved to: {csv_path}")
            messagebox.showinfo("Done", f"Finished!\n\n"
                                        f"Total cells: {total_cells}\n"
                                        f"Images processed: {len(results)}\n"
                                        f"Results: {csv_path}")
        except Exception as exc:
            log(f"{exc}")
            messagebox.showerror("Error", str(exc))
        finally:
            run_btn.configure(state="normal")
            progress["value"] = 100

    run_btn = tk.Button(root, text="▶  Count Cells", font=FONT_H,
                        bg=ACC, fg="#111827", activebackground="#34d399",
                        relief="flat", padx=16, pady=6, command=run)
    run_btn.grid(row=6, column=0, columnspan=3, pady=(6, 18))

    root.mainloop()


# ── CLI fallback ──────────────────────────────────────────────────────────────

def launch_cli():
    parser = argparse.ArgumentParser(description="Cellpose cell counter (CLI)")
    parser.add_argument("folder", help="Path to image folder")
    parser.add_argument("--model",    default="cyto3",
                        choices=["cyto3","cyto2","cyto","nuclei"])
    parser.add_argument("--diameter", type=float, default=30.0)
    parser.add_argument("--flow-threshold",    type=float, default=0.4)
    parser.add_argument("--cellprob-threshold",type=float, default=0.0)
    parser.add_argument("--no-overlays", action="store_true")
    args = parser.parse_args()

    results = process_folder(
        args.folder,
        model_type         = args.model,
        diameter           = args.diameter,
        flow_threshold     = args.flow_threshold,
        cellprob_threshold = args.cellprob_threshold,
        save_overlays      = not args.no_overlays,
    )
    write_csv(results, args.folder)
    total = sum(r["n_cells"] for r in results if r["n_cells"] >= 0)
    print(f"\nGrand total: {total} cells across {len(results)} image(s)")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        launch_cli()
    elif HAS_TK:
        launch_gui()
    else:
        print("Tkinter not available. Usage:\n  python cellpose_counter.py <folder> [options]")
        launch_cli()
