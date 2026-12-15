
from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from pathlib import Path
from tkinter import PhotoImage, filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from PIL import Image, ImageTk

import core


T = {
    "bg": "#F0EEF6",
    "card": "#F0F4FF",
    "border": "#D4D3E6",
    "text": "#150C92",
    "muted": "#536492",
    "primary": "#BE2163",
    "primary_hover": "#D33C7B",
    "soft": "#E99DC7",
    "soft_hover": "#6D5065",
    "input": "#F6F7FB",
    "knn": "#1B205F",
    "lr": "#A84F7C",
    "actual": "#E38C72",
    "danger": "#FF006A",
}

FONT = "Segoe UI" if sys.platform == "win32" else "Helvetica"

matplotlib.rcParams.update({
    "figure.facecolor": T["card"], "axes.facecolor": T["card"],
    "axes.edgecolor": T["border"], "axes.labelcolor": T["muted"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": T["text"],
    "axes.grid": True, "grid.color": T["border"], "grid.alpha": 0.7,
    "xtick.color": T["muted"], "ytick.color": T["muted"], "text.color": T["text"],
    "legend.frameon": False,
})


def apply_theme(root: tk.Tk) -> None:
    s = ttk.Style(root)
    s.theme_use("clam")
    root.configure(bg=T["bg"])
    s.configure(".", background=T["bg"], foreground=T["text"], font=(FONT, 10), bordercolor=T["border"])
    s.configure("Card.TLabel", background=T["card"])
    s.configure("Title.TLabel", background=T["card"], font=(FONT, 13, "bold"))

    for name, bg, fg, hover in (("Primary", T["primary"], "white", T["primary_hover"]),("Soft", T["soft"], T["primary_hover"], T["soft_hover"])):
        s.configure(f"{name}.TButton", background=bg, foreground=fg, borderwidth=0,font=(FONT, 10, "bold"), padding=(14, 8))
        s.map(f"{name}.TButton", background=[("active", hover)])

    s.configure("Treeview", background=T["card"], fieldbackground=T["card"], rowheight=28, borderwidth=0)
    s.configure("Treeview.Heading", background=T["soft"], foreground=T["primary_hover"],
                font=(FONT, 10, "bold"), relief="flat")
    s.map("Treeview", background=[("selected", T["primary"])], foreground=[("selected", "white")])

    s.configure("TNotebook", background=T["card"], borderwidth=0)
    s.configure("TNotebook.Tab", background=T["soft"], foreground=T["muted"], padding=(10, 6), borderwidth=0)
    s.map("TNotebook.Tab", background=[("selected", T["card"])], foreground=[("selected", T["primary"])])

    for bar in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
        s.configure(bar, background=T["soft"], troughcolor=T["card"], bordercolor=T["border"],
                    lightcolor=T["soft"], darkcolor=T["soft"], arrowcolor=T["primary"])
        s.map(bar, background=[("active", T["primary_hover"])])

    for w in ("TCombobox", "TSpinbox", "TEntry"):
        s.configure(w, fieldbackground=T["input"], padding=5)


def card(parent) -> tk.Frame:
    return tk.Frame(parent, bg=T["card"], highlightbackground=T["border"], highlightthickness=1)


class SubjectDialog(tk.Toplevel):
    COLS = ("#", "age", "sex", "bmi", "children", "smoker", "region", "charges")

    def __init__(self, master, subjects):
        super().__init__(master, bg=T["card"])
        self.title("Saved test subjects")
        self.geometry("760x480")
        self.transient(master)
        self.subjects, self.result = subjects, []

        self.tree = ttk.Treeview(self, columns=self.COLS, show="headings", selectmode="extended")
        for c in self.COLS:
            self.tree.heading(c, text=c.capitalize())
            self.tree.column(c, width=60, anchor="center")
        for i, s in enumerate(subjects):
            r = s["record"]
            self.tree.insert("", "end", iid=str(i), values=(
                i + 1, r["age"], r["sex"], r["bmi"], r["children"], r["smoker"], r["region"],
                f"{s['actual']:,.0f}"))

        buttons = tk.Frame(self, bg=T["card"], pady=10, padx=10)
        buttons.pack(side="bottom", fill="x")
        ttk.Button(buttons, text="Add selected", style="Primary.TButton", command=self._ok).pack(side="right")
        ttk.Button(buttons, text="Cancel", style="Soft.TButton", command=self.destroy).pack(side="right", padx=8)
        self.tree.pack(fill="both", expand=True, padx=10, pady=(10, 0))
        self.tree.bind("<Double-1>", lambda e: self._ok())
        self.grab_set()

    def _ok(self):
        self.result = [self.subjects[int(i)] for i in self.tree.selection()]
        if self.result:
            self.destroy()
        else:
            messagebox.showinfo("Nothing selected", "Select at least one row.", parent=self)



class ScrollFigure(tk.Frame):
    BAR = 16

    def __init__(self, master, fig):
        super().__init__(master, bg=T["card"])
        self.need = (0, 0)
        self.host = tk.Canvas(self, bg=T["card"], highlightthickness=0, bd=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.host.yview)
        self.hbar = ttk.Scrollbar(self, orient="horizontal", command=self.host.xview)
        self.host.configure(yscrollcommand=self.vbar.set, xscrollcommand=self.hbar.set)
        self.host.grid(row=0, column=0, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = FigureCanvasTkAgg(fig, master=self.host)
        self.widget = self.canvas.get_tk_widget()
        self.widget.configure(width=200, height=160)
        self.window = self.host.create_window(0, 0, window=self.widget, anchor="nw")
        self.bind("<Configure>", self._layout)
        self.host.bind("<Configure>", self._layout)
        for w in (self, self.host, self.widget):
            w.bind("<Enter>", self._bind_wheel, "+")
            w.bind("<Leave>", self._unbind_wheel, "+")

    def set_need(self, width=0, height=0):
        self.need = (int(width), int(height))
        self.host.xview_moveto(0)
        self.host.yview_moveto(0)
        self._layout()

    def _layout(self, _event=None):
        fw, fh = self.winfo_width(), self.winfo_height()
        if fw < 2 or fh < 2:
            return
        need_w, need_h = self.need
        show_h = need_w > fw - (self.BAR if need_h > fh else 0)
        show_v = need_h > fh - (self.BAR if show_h else 0)
        self._toggle(self.vbar, show_v, row=0, column=1, sticky="ns")
        self._toggle(self.hbar, show_h, row=1, column=0, sticky="ew")
        vw = max(fw - (self.BAR if show_v else 0), 2)
        vh = max(fh - (self.BAR if show_h else 0), 2)
        w, h = max(vw, need_w), max(vh, need_h)
        self.host.itemconfigure(self.window, width=w, height=h)
        self.host.configure(scrollregion=(0, 0, w, h))

    @staticmethod
    def _toggle(bar, show, **grid):
        if show and not bar.winfo_ismapped():
            bar.grid(**grid)
        elif not show and bar.winfo_ismapped():
            bar.grid_remove()

    def _wheel(self, event):
        if getattr(event, "num", None) == 4:
            step = -1
        elif getattr(event, "num", None) == 5:
            step = 1
        else:
            step = -1 if event.delta > 0 else 1
        sideways = bool(event.state & 0x0001)
        if self.vbar.winfo_ismapped() and not sideways:
            self.host.yview_scroll(step * 3, "units")
        elif self.hbar.winfo_ismapped():
            self.host.xview_scroll(step * 3, "units")

    def _bind_wheel(self, _event):
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.host.bind_all(seq, self._wheel)

    def _unbind_wheel(self, _event):
        under = self.winfo_containing(*self.winfo_pointerxy())
        if under is not None and str(under).startswith(str(self)):
            return
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.host.unbind_all(seq)


class PlotPanel(ttk.Notebook):
    SCROLL_TABS = ("Predictions", "Classes")
    GROUPS = {
        "Run results": ("Predictions", "Classes"),
        "Numerical": ("Test fit", "LR fit", "Residuals", "KNN k", "Metrics", "Dataset"),
        "Images": ("Image confusion", "Image scores", "Image splits"),
        "Text": ("Text confusion", "Text scores", "Text C curve", "Text classes"),
    }

    def __init__(self, master, hub: core.NumericalModels, get_model):
        super().__init__(master)
        self.hub, self.get_model = hub, get_model
        self.figs, self.subs, self.tab_frames, self.group_of, self.drawn = {}, {}, {}, {}, set()
        self.scrolls = {}
        self.drawers = {
            "Test fit": self.draw_test_fit, "LR fit": self.draw_lr_fit, "Residuals": self.draw_residuals,
            "KNN k": self.draw_k_curve, "Metrics": self.draw_metrics, "Dataset": self.draw_dataset,
            "Image confusion": self.draw_image_confusion, "Image scores": self.draw_image_scores,
            "Image splits": self.draw_image_splits,
            "Text confusion": self.draw_text_confusion, "Text scores": self.draw_text_scores,
            "Text C curve": self.draw_text_c_curve,
            "Text classes": self.draw_text_classes,
        }
        for group, tabs in self.GROUPS.items():
            holder = tk.Frame(self, bg=T["card"])
            self.add(holder, text=group)
            sub = ttk.Notebook(holder)
            sub.pack(fill="both", expand=True)
            sub.bind("<<NotebookTabChanged>>", self._refresh)
            self.subs[group] = (holder, sub)
            for name in tabs:
                frame = tk.Frame(sub, bg=T["card"])
                sub.add(frame, text=name)
                fig = Figure(figsize=(6, 4), layout="tight")
                if name in self.SCROLL_TABS:
                    holder_fig = ScrollFigure(frame, fig)
                    holder_fig.pack(fill="both", expand=True)
                    self.scrolls[name] = holder_fig
                    canvas = holder_fig.canvas
                else:
                    canvas = FigureCanvasTkAgg(fig, master=frame)
                    canvas.get_tk_widget().configure(width=200, height=160)
                    canvas.get_tk_widget().pack(fill="both", expand=True)
                self.figs[name], self.tab_frames[name], self.group_of[name] = (fig, canvas), frame, group
        self.bind("<<NotebookTabChanged>>", self._refresh)

        self.draw_predictions([])
        self.draw_classes([])

    def _ax(self, tab, title="", xlabel="", ylabel=""):
        fig, _ = self.figs[tab]
        fig.clear()
        ax = fig.add_subplot(111)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return ax

    def _done(self, tab, legend=True):
        fig, canvas = self.figs[tab]
        if legend:
            fig.axes[0].legend()
        canvas.draw()

    def _empty(self, tab, title, message):
        ax = self._ax(tab, title)
        ax.axis("off")
        ax.text(0.5, 0.5, message, ha="center", va="center", color=T["muted"], transform=ax.transAxes)
        self._done(tab, legend=False)

    def _refresh(self, _event=None):
        try:
            group = self.tab(self.select(), "text")
            sub = self.subs[group][1]
            name = sub.tab(sub.select(), "text")
        except tk.TclError:
            return
        if name in self.drawers and name not in self.drawn:
            self.drawn.add(name)
            try:
                self.drawers[name]()
            except Exception as e:
                self._empty(name, name, f"Could not draw this chart\n{e}")

    def show(self, tab):
        holder, sub = self.subs[self.group_of[tab]]
        self.select(holder)
        sub.select(self.tab_frames[tab])
        self._refresh()

    def draw_predictions(self, results):
        if not results:
            self.scrolls["Predictions"].set_need()
            return self._empty("Predictions", "Predicted charges per input", "Add numerical inputs and press Run models\nto see their predictions here.")
        series = [("KNN", "knn"), ("Linear Regression", "lr")]
        if any(r["actual"] is not None for r in results):
            series.append(("Actual", "actual"))
        self.scrolls["Predictions"].set_need(width=140 + len(results) * (26 * len(series) + 30))
        ax = self._ax("Predictions", "Predicted charges per input", "input", "charges")
        w = 0.8 / len(series)
        x = np.arange(len(results))
        for i, (label, key) in enumerate(series):
            vals = [r[key] or 0 for r in results]
            ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=label, color=T[key])
        ax.set_xticks(x)
        ax.set_xticklabels([r["label"] for r in results])
        ax.legend(loc="upper left", ncol=len(series), fontsize=8)
        ax.margins(y=0.15)
        self._done("Predictions", legend=False)

    def draw_classes(self, results):
        if not results:
            self.scrolls["Classes"].set_need()
            return self._empty("Classes", "Class probabilities per input", "Add text or image inputs and press Run models\nto see their class probabilities here.")
        fig, canvas = self.figs["Classes"]
        fig.clear()
        shown = results
        cols = 1 if len(shown) == 1 else 2
        rows = -(-len(shown) // cols)
        self.scrolls["Classes"].set_need(height=rows * 260 if rows > 1 else 0)
        axes = fig.subplots(rows, cols, squeeze=False).flatten()
        palette = [T["primary"], T["knn"], T["actual"], T["lr"]]
        for ax, r in zip(axes, shown):
            models = [(name, res) for name, res in r["models"] if res.get("probs")]
            names = list(models[0][1]["probs"]) if models else []
            y = np.arange(len(names))
            h = 0.8 / max(len(models), 1)
            for i, (name, res) in enumerate(models):
                ax.barh(y + (i - (len(models) - 1) / 2) * h, [res["probs"][n] for n in names], h,
                        color=palette[i % len(palette)], label=f"{name}: {res['label']}")
            for name, res in r["models"]:
                if not res.get("probs"):
                    ax.plot([], [], " ", label=f"{name}: {res['label']}")
            ax.set_yticks(y)
            ax.set_yticklabels(names)
            ax.set_xlim(0, 1)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.tick_params(labelsize=8)
            ax.set_title(r["label"], fontsize=9)
            if r["models"]:
                ax.legend(fontsize=7, loc="best")
        for ax in axes[len(shown):]:
            ax.axis("off")
        canvas.draw()

    def draw_test_fit(self):
        y, pk, pl = self.hub.test_predictions()
        ax = self._ax("Test fit", "Saved test set: actual vs predicted", "actual charges", "predicted charges")
        ax.scatter(y, pk, s=20, alpha=0.7, color=T["knn"], label=f"KNN (k={self.hub.best_k})")
        ax.scatter(y, pl, s=20, alpha=0.7, color=T["lr"], label="Linear Regression")
        ax.plot([y.min(), y.max()], [y.min(), y.max()], "--", color=T["danger"], label="perfect prediction")
        self._done("Test fit")

    def draw_lr_fit(self):
        h = self.hub
        ax = self._ax("LR fit", "Linear Regression: actual vs predicted", "actual charges", "predicted charges")
        for name, X, y, color in (("train", h.X_train, h.y_train, T["soft"]),
                                  ("valid", h.X_valid, h.y_valid, T["actual"]),
                                  ("test", h.X_test, h.y_test, T["lr"])):
            ax.scatter(y, h.lr.predict(X), s=16, alpha=0.7, color=color, label=name)
        ax.plot([h.y_test.min(), h.y_test.max()], [h.y_test.min(), h.y_test.max()], "--",
                color=T["danger"], label="ideal line")
        self._done("LR fit")

    def draw_residuals(self):
        y, pk, pl = self.hub.test_predictions()
        fig, canvas = self.figs["Residuals"]
        fig.clear()
        left, right = fig.subplots(1, 2)
        left.scatter(pk, y - pk, s=14, alpha=0.7, color=T["knn"], label="KNN")
        left.scatter(pl, y - pl, s=14, alpha=0.7, color=T["lr"], label="Linear Regression")
        left.axhline(0, color=T["danger"], linestyle="--")
        left.set_title("Residuals vs predictions")
        left.set_xlabel("predicted charges")
        left.set_ylabel("residual (actual - predicted)")
        right.hist(y - pk, bins=30, alpha=0.7, color=T["knn"], label="KNN", edgecolor="white")
        right.hist(y - pl, bins=30, alpha=0.7, color=T["lr"], label="Linear Regression", edgecolor="white")
        right.axvline(0, color=T["danger"], linestyle="--")
        right.set_title("Residual distribution")
        right.set_xlabel("residual")
        right.set_ylabel("count")
        left.legend()
        right.legend()
        canvas.draw()

    def draw_k_curve(self):
        ks, scores = self.hub.k_curve()
        ax = self._ax("KNN k", "KNN validation RMSE vs k", "k", "validation RMSE")
        ax.plot(ks, scores, marker="o", color=T["knn"])
        ax.axvline(self.hub.best_k, color=T["actual"], linestyle="--", label=f"model uses k = {self.hub.best_k}")
        self._done("KNN k")

    def draw_metrics(self):
        y, pk, pl = self.hub.test_predictions()
        mk, ml = core.metrics(y, pk), core.metrics(y, pl)
        fig, _ = self.figs["Metrics"]
        fig.clear()
        for ax, names, title in zip(fig.subplots(1, 2), (["RMSE", "MAE"], ["R2"]),
                                    ("Error (lower is better)", "R2 (higher is better)")):
            x = np.arange(len(names))
            ax.bar(x - 0.18, [mk[n] for n in names], 0.36, color=T["knn"], label="KNN")
            ax.bar(x + 0.18, [ml[n] for n in names], 0.36, color=T["lr"], label="Linear Regression")
            ax.set_xticks(x)
            ax.set_xticklabels(names)
            ax.set_title(title)
            ax.legend()
        self.figs["Metrics"][1].draw()

    def draw_dataset(self):
        df = pd.read_csv(core.find_file("data.csv"), na_values=["n/a", "NA", "nan", "?", "-", " "])
        df = df.dropna(subset=["bmi", "charges", "smoker"])
        ax = self._ax("Dataset", "data.csv: charges vs BMI", "bmi", "charges")
        for flag, color in (("no", T["lr"]), ("yes", T["danger"])):
            d = df[df["smoker"] == flag]
            ax.scatter(d["bmi"], d["charges"], s=14, alpha=0.6, color=color, label=f"smoker: {flag}")
        self._done("Dataset")

    def _confusions(self, tab, labels, reports, extra=""):
        fig, canvas = self.figs[tab]
        fig.clear()
        good = {name: r for name, r in reports.items() if "cm" in r}
        if not good:
            return self._empty(tab, tab, "\n".join(f"{n}: {r.get('error', '')}" for n, r in reports.items()))
        cmap = LinearSegmentedColormap.from_list("app", [T["card"], T["primary"]])
        axes = fig.subplots(1, len(good), squeeze=False).flatten()
        for ax, (name, r) in zip(axes, good.items()):
            cm = r["cm"]
            ax.imshow(cm, cmap=cmap)
            ax.grid(False)
            ax.set_title(f"{name}\nacc {r['accuracy']:.1%}, {extra}F1 {r['f1']:.2f}", fontsize=8, loc="center")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("Predicted label")
            for row in range(cm.shape[0]):
                for col in range(cm.shape[1]):
                    ax.text(col, row, cm[row, col], ha="center", va="center", fontsize=8,
                            color="white" if cm[row, col] > cm.max() / 2 else T["text"])
        axes[0].set_ylabel("True label")
        canvas.draw()

    def _scores(self, tab, title, reports, f1_name):
        good = {name: r for name, r in reports.items() if "cm" in r}
        if not good:
            return self._empty(tab, title, "No model could be evaluated.")
        ax = self._ax(tab, title, "", "score")
        names = list(good)
        x = np.arange(len(names))
        for i, (key, label, color) in enumerate((("accuracy", "Accuracy", T["knn"]), ("f1", f1_name, T["lr"]))):
            vals = [good[n][key] for n in names]
            bars = ax.bar(x + (i - 0.5) * 0.36, vals, 0.36, color=color, label=label)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0, 1.1)
        self._done(tab)

    def draw_image_confusion(self):
        rep = self.get_model("image").test_report()
        self._confusions("Image confusion", rep["labels"], rep["reports"], "macro ")

    def draw_image_scores(self):
        rep = self.get_model("image").test_report()
        self._scores("Image scores", "Image models on the test set", rep["reports"], "Macro F1")

    def draw_image_splits(self):
        rep = self.get_model("image").test_report()
        ax = self._ax("Image splits", "Images per class in each split", "flower class", "number of images")
        x = np.arange(len(rep["labels"]))
        w = 0.8 / len(rep["counts"])
        for i, (split, color) in enumerate(zip(rep["counts"], (T["knn"], T["lr"], T["actual"]))):
            ax.bar(x + (i - 1) * w, rep["counts"][split], w, label=split, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(rep["labels"])
        self._done("Image splits")

    def draw_text_confusion(self):
        rep = self.get_model("text").test_report()
        self._confusions("Text confusion", rep["labels"], rep["reports"], "spam ")

    def draw_text_scores(self):
        rep = self.get_model("text").test_report()
        self._scores("Text scores", "Text models on the test set", rep["reports"], "F1 Macro")

    def _show_saved_png(self, tab, filename):
        img = np.asarray(Image.open(core.find_file(filename)).convert("RGB"))
        ax = self._ax(tab)
        ax.imshow(img)
        ax.axis("off")
        self._done(tab, legend=False)

    def draw_text_c_curve(self):
        self._show_saved_png("Text C curve", "logreg_validation_vs_C.png")

    def draw_text_classes(self):
        self._show_saved_png("Text classes", "class_distribution.png")



if sys.platform == "win32":
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("mlproject.gui.1")
    except Exception:
        pass


class App(tk.Tk):
    CLASSIFIERS = {"text": core.TextModels, "image": core.ImageModels}

    def __init__(self):
        super().__init__()
        self.title("ML project")
        self.geometry("1200x780")
        self.minsize(950, 620)
        apply_theme(self)
        self._set_icons()

        try:
            self.hub = core.NumericalModels()
        except Exception as e:
            messagebox.showerror("Could not load the models", str(e))
            self.destroy()
            sys.exit(1)
        self.loaded = {}
        self.subjects = self.hub.saved_subjects()

        self.items: list[dict] = []
        self.img_paths: list[str] = []
        self.thumbs: list = []
        self.vars = {"age": tk.StringVar(value="30"), "sex": tk.StringVar(value="male"),
                     "bmi": tk.StringVar(value="25.0"), "children": tk.StringVar(value="0"),"smoker": tk.StringVar(value="no"), "region": tk.StringVar(value="southwest")}

        self._build_footer()
        self._build_body()
        self.choose_type("numeric")

    def _set_icons(self):
        png, ico = core.BASE / "icon.png", core.BASE / "icon2.ico"
        try:
            if png.is_file():
                self._icon = PhotoImage(file=str(png))
                self.iconphoto(True, self._icon)
            if ico.is_file() and sys.platform == "win32":
                self.iconbitmap(str(ico))
        except tk.TclError:
            pass

    def _build_footer(self):
        foot = ttk.Frame(self, padding=(20, 8, 20, 16))
        foot.pack(side="bottom", fill="x")
        ttk.Button(foot, text="Run models", style="Primary.TButton", command=self.run_models).pack(side="left")
        ttk.Button(foot, text="Run saved experiment", style="Soft.TButton",
                   command=self.run_experiment).pack(side="left", padx=10)

    def _build_body(self):
        body = ttk.Frame(self, padding=20)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=4)
        body.columnconfigure(1, weight=7)
        body.rowconfigure(0, weight=1)
        self._build_inputs(body)
        self._build_results(body)

    def _build_inputs(self, body):
        left = card(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        inner = tk.Frame(left, bg=T["card"], padx=18, pady=16)
        inner.pack(fill="both", expand=True)

        ttk.Label(inner, text="Choose the input type", style="Title.TLabel").pack(anchor="w", pady=(0, 8))
        row = tk.Frame(inner, bg=T["card"])
        row.pack(fill="x")
        self.type_buttons = {}
        for i, (kind, label) in enumerate((("numeric", "Numerical"), ("image", "Images"), ("text", "Text"))):
            b = ttk.Button(row, text=label, style="Soft.TButton", command=lambda k=kind: self.choose_type(k))
            b.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0))
            row.columnconfigure(i, weight=1, uniform="t")
            self.type_buttons[kind] = b

        self.form = tk.Frame(inner, bg=T["card"])
        self.form.pack(fill="x", pady=(14, 0))

        bottom = tk.Frame(inner, bg=T["card"])
        bottom.pack(side="bottom", fill="x", pady=(10, 0))
        ttk.Button(bottom, text="Remove selected", style="Soft.TButton", command=self.remove_selected).pack(side="left")
        ttk.Button(bottom, text="Clear all", style="Soft.TButton", command=self.clear_all).pack(side="left", padx=8)

        ttk.Label(inner, text="Queue", style="Title.TLabel").pack(anchor="w", pady=(18, 4))
        box = tk.Frame(inner, bg=T["card"], highlightbackground=T["border"], highlightthickness=1)
        box.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(box, columns=("n", "type", "input"), show="headings", height=4)
        for col, text, w, stretch in (("n", "#", 36, False), ("type", "Type", 90, False), ("input", "Input", 240, True)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=w, stretch=stretch, anchor="w")
        self.tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        sb.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.bind("<Delete>", lambda e: self.remove_selected())

    def _build_results(self, body):
        right = card(body)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        rin = tk.Frame(right, bg=T["card"], padx=18, pady=16)
        rin.pack(fill="both", expand=True)
        ttk.Label(rin, text="Results", style="Title.TLabel").pack(anchor="w", pady=(0, 8))

        pane = tk.PanedWindow(rin, orient="vertical", sashwidth=8, bd=0, bg=T["card"])
        pane.pack(fill="both", expand=True)
        wrap = tk.Frame(pane, bg=T["card"])
        self.out = tk.Text(wrap, wrap="word", relief="flat", bg=T["card"], fg=T["text"], font=(FONT, 10),
                           padx=4, pady=4, state="disabled", cursor="arrow", highlightthickness=0, height=5)
        osb = ttk.Scrollbar(wrap, orient="vertical", command=self.out.yview)
        self.out.configure(yscrollcommand=osb.set)
        self.out.pack(side="left", fill="both", expand=True)
        osb.pack(side="right", fill="y")
        self.plots = PlotPanel(pane, self.hub, self.get_model)
        pane.add(wrap, minsize=90)
        pane.add(self.plots, minsize=220)
        self.after(150, lambda: pane.sash_place(0, 0, max(110, int(pane.winfo_height() * 0.30))))

        for tag, font, color in (("h", (FONT, 12, "bold"), T["primary"]), ("k", (FONT, 10), T["muted"]),("v", (FONT, 11, "bold"), T["text"]), ("knn", (FONT, 12, "bold"), T["knn"]),
                                 ("lr", (FONT, 12, "bold"), T["lr"]), ("actual", (FONT, 12, "bold"), T["actual"]),("label", (FONT, 12, "bold"), T["primary"]),("warn", (FONT, 10), T["danger"])):
            self.out.tag_configure(tag, font=font, foreground=color)
        self.out.tag_configure("h", spacing1=12)
        self.out.tag_configure("mono", font=("Courier", 10))


    def write(self, text, tag=None):
        self.out.configure(state="normal")
        self.out.insert("end", text, tag)
        self.out.configure(state="disabled")

    def clear_out(self):
        self.out.configure(state="normal")
        self.out.delete("1.0", "end")
        self.out.configure(state="disabled")
        self.thumbs.clear()

    def add_item(self, kind, payload, actual=None):
        self.items.append({"kind": kind, "payload": payload, "actual": actual})
        self.refresh_tree()

    def refresh_tree(self):
        self.tree.delete(*self.tree.get_children())
        for i, it in enumerate(self.items):
            self.tree.insert("", "end", iid=str(i),
                             values=(i + 1, it["kind"].capitalize(), core.describe(it["kind"], it["payload"])))

    def remove_selected(self):
        for i in sorted((int(x) for x in self.tree.selection()), reverse=True):
            del self.items[i]
        self.refresh_tree()

    def clear_all(self):
        self.items.clear()
        self.refresh_tree()

    def choose_type(self, kind):
        for k, b in self.type_buttons.items():
            b.configure(style="Primary.TButton" if k == kind else "Soft.TButton")
        for w in self.form.winfo_children():
            w.destroy()
        {"numeric": self.form_numeric, "image": self.form_image, "text": self.form_text}[kind]()

    def form_numeric(self):
        f = self.form
        fields = [("Age", "age", (0, 120, 1)), ("Sex", "sex", core.SEXES),
                  ("BMI", "bmi", (10, 80, 0.1)), ("Children", "children", (0, 15, 1)),
                  ("Smoker", "smoker", core.YESNO), ("Region", "region", core.REGIONS)]
        for c in (0, 1):
            f.columnconfigure(c, weight=1, uniform="n")
        for i, (label, key, spec) in enumerate(fields):
            r, c = divmod(i, 2)
            pad = (0, 8) if c == 0 else (8, 0)
            ttk.Label(f, text=label, style="Card.TLabel").grid(row=r * 2, column=c, sticky="w", padx=pad)
            if isinstance(spec, tuple):
                w = ttk.Spinbox(f, from_=spec[0], to=spec[1], increment=spec[2], textvariable=self.vars[key], width=8)
            else:
                w = ttk.Combobox(f, values=spec, textvariable=self.vars[key], state="readonly", width=8)
            w.grid(row=r * 2 + 1, column=c, sticky="ew", padx=pad, pady=(0, 8))
        btns = tk.Frame(f, bg=T["card"])
        btns.grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Button(btns, text="Add to queue", style="Primary.TButton", command=self.add_numeric).pack(side="left")
        ttk.Button(btns, text="Saved subject", style="Soft.TButton", command=self.add_subjects).pack(side="left", padx=8)

    def form_image(self):
        ttk.Button(self.form, text="Choose images", style="Soft.TButton", command=self.pick_images).pack(anchor="w")
        self.img_label = ttk.Label(self.form, style="Card.TLabel", wraplength=380, justify="left")
        self.img_label.pack(anchor="w", pady=10)
        self.update_img_label()
        ttk.Button(self.form, text="Add to queue", style="Primary.TButton", command=self.add_images).pack(anchor="w")

    def form_text(self):
        self.text_box = tk.Text(self.form, height=5, width=10, wrap="word", relief="flat", bg=T["input"],
                                fg=T["text"], font=(FONT, 10), padx=10, pady=8, insertbackground=T["primary"],
                                highlightthickness=1, highlightbackground=T["border"], highlightcolor=T["primary"])
        self.text_box.pack(fill="x")
        ttk.Button(self.form, text="Add to queue", style="Primary.TButton",
                   command=self.add_text).pack(anchor="w", pady=(10, 0))

    def update_img_label(self):
        names = [Path(p).name for p in self.img_paths]
        text = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
        self.img_label.configure(text=text or "No images chosen")


    def add_numeric(self):
        try:
            rec = core.validate_record({k: v.get() for k, v in self.vars.items()})
        except ValueError as e:
            return messagebox.showerror("Check the values", str(e))
        self.add_item("numeric", rec)

    def add_subjects(self):
        dlg = SubjectDialog(self, self.subjects)
        self.wait_window(dlg)
        for s in dlg.result:
            self.add_item("numeric", s["record"], actual=s["actual"])

    def pick_images(self):
        paths = filedialog.askopenfilenames(
            title="Choose image(s)",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff"), ("All files", "*.*")])
        if paths:
            self.img_paths = list(paths)
            self.update_img_label()

    def add_images(self):
        if not self.img_paths:
            return messagebox.showinfo("No images", "Choose at least one image first.")
        for p in self.img_paths:
            self.add_item("image", p)
        self.img_paths = []
        self.update_img_label()

    def add_text(self):
        raw = self.text_box.get("1.0", "end").strip()
        if not raw:
            return messagebox.showinfo("No text", "Type some text first.")
        self.add_item("text", raw)
        self.text_box.delete("1.0", "end")


    def run_models(self):
        if not self.items:
            return messagebox.showinfo("Nothing to run", "Add at least one input first.")
        self.clear_out()
        numeric_results, class_results, warned = [], [], set()
        for n, it in enumerate(self.items, start=1):
            kind, payload = it["kind"], it["payload"]
            self.write(f"Input {n}  -  {kind}\n", "h")
            self.write(core.describe(kind, payload) + "\n", "k")
            if kind == "numeric":
                self.run_numeric(n, payload, it["actual"], numeric_results)
            else:
                if kind == "image":
                    self.show_thumbnail(payload)
                self.run_classifier(kind, n, payload, class_results, warned)
            self.write("\n")
        self.plots.draw_predictions(numeric_results)
        self.plots.draw_classes(class_results)
        self.plots.show("Predictions" if numeric_results else "Classes")

    def run_numeric(self, n, rec, actual, collector):
        pred = self.hub.predict(rec)
        self.write("  KNN ", "k")
        self.write(f"{pred['knn']:,.2f}\n", "knn")
        self.write("  Linear Regression ", "k")
        self.write(f"{pred['lr']:,.2f}\n", "lr")
        if actual is not None:
            self.write("  Actual ", "k")
            self.write(f"{actual:,.2f}\n", "actual")
        collector.append({"label": f"#{n}", "knn": pred["knn"], "lr": pred["lr"], "actual": actual})

    def get_model(self, kind):
        if kind not in self.loaded:
            self.loaded[kind] = self.CLASSIFIERS[kind]()
        return self.loaded[kind]

    def run_classifier(self, kind, n, payload, collector, warned):
        try:
            group = self.get_model(kind)
        except Exception as e:
            return self.write(f"  Could not load the {kind} models: {e}\n", "warn")
        if kind not in warned:
            warned.add(kind)
            for err in group.errors:
                self.write(f"  Skipped {err}\n", "warn")
        results = group.predict(payload)
        for name, result in results:
            self.write(f"  {name:<22}", "k")
            if "error" in result:
                self.write(f"could not predict: {result['error']}\n", "warn")
                continue
            self.write(result["label"], "label")
            info = [f"{result['confidence']:.1%}"] if result["confidence"] is not None else []
            if result["detail"]:
                info.append(result["detail"])
            self.write(f"   {'  |  '.join(info)}\n", "k")
        collector.append({"label": f"#{n} {kind}", "models": [(m, r) for m, r in results if "error" not in r]})

    def show_thumbnail(self, path):
        try:
            img = Image.open(path)
            img.thumbnail((200, 200))
            photo = ImageTk.PhotoImage(img)
            self.thumbs.append(photo)
            self.out.configure(state="normal")
            self.out.insert("end", "  ")
            self.out.image_create("end", image=photo)
            self.out.insert("end", "\n")
            self.out.configure(state="disabled")
        except Exception as e:
            self.write(f"  Could not open image: {e}\n", "warn")

    def run_experiment(self):
        y, pk, pl = self.hub.test_predictions()
        mk, ml = core.metrics(y, pk), core.metrics(y, pl)
        self.clear_out()
        self.write("Saved experiment\n", "h")
        self.write(f"Numerical: {len(y)} test subjects\n", "k")
        self.write(f"{'':22}{'RMSE':>12}{'MAE':>12}{'R2':>10}\n", "mono")
        for name, m in ((f"KNN (k={self.hub.best_k})", mk), ("Linear Regression", ml)):
            self.write(f"{name:22}{m['RMSE']:>12,.1f}{m['MAE']:>12,.1f}{m['R2']:>10.3f}\n", "mono")
        for kind, title, f1_name in (("image", "Images", "Macro F1"), ("text", "Text", "Spam F1")):
            self.write(f"\n{title}\n", "h")
            try:
                group = self.get_model(kind)
                rep = group.test_report()
            except Exception as e:
                self.write(f"  Could not evaluate: {e}\n", "warn")
                continue
            self.write(f"{'':22}{'Accuracy':>12}{f1_name:>12}\n", "mono")
            for name, r in rep["reports"].items():
                if "error" in r:
                    self.write(f"{name:22}  {r['error']}\n", "warn")
                else:
                    self.write(f"{name:22}{r['accuracy']:>12.1%}{r['f1']:>12.3f}\n", "mono")
            for err in group.errors:
                self.write(f"  Skipped {err}\n", "warn")
        self.plots.show("Test fit")


if __name__ == "__main__":
    App().mainloop()


