import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    from xrd_converter_core import (
        extract_experimental_parameters,
        list_xrd_files,
        process_xrd_data,
    )
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from xrd_converter_core import (
        extract_experimental_parameters,
        list_xrd_files,
        process_xrd_data,
    )


class XRDConverterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("XRD Multi-Format Converter")
        self.root.geometry("580x420")
        self.root.resizable(False, False)

        style = ttk.Style()
        style.theme_use('clam')

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(expand=True, fill="both", padx=10, pady=10)

        self.setup_single_file_tab()
        self.setup_batch_folder_tab()

    def setup_single_file_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text=" Single File Conversion ")

        lbl = ttk.Label(tab, text="Select a specific XRD Data File (.csv, .xrdml):", font=("Helvetica", 10, "bold"))
        lbl.pack(anchor="w", padx=15, pady=10)

        frame = ttk.Frame(tab)
        frame.pack(fill="x", padx=15)

        self.file_path_var = tk.StringVar()
        self.file_entry = ttk.Entry(frame, textvariable=self.file_path_var, width=48)
        self.file_entry.pack(side="left", padx=(0, 10), ipady=3)

        btn_browse = ttk.Button(frame, text="Browse...", command=self.browse_file)
        btn_browse.pack(side="left")

        btn_convert = ttk.Button(tab, text="Convert Dataset", command=self.convert_single_file)
        btn_convert.pack(side="bottom", pady=15, ipadx=15, ipady=3)

        self.param_frame = ttk.LabelFrame(tab, text=" Experimental Parameters Summary Box ")
        self.param_frame.pack(fill="both", expand=True, padx=15, pady=(10, 0))

        self.param_text = tk.Text(self.param_frame, wrap="word", background="#f9f9f9", font=("Consolas", 10), height=10)
        self.param_text.pack(fill="both", expand=True, padx=5, pady=5)
        self.param_text.insert("1.0", "Awaiting execution parameters array loading processing trigger...")
        self.param_text.config(state="disabled")

    def setup_batch_folder_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text=" Batch Folder Conversion ")

        lbl = ttk.Label(tab, text="Convert all matching data profiles within directory:", font=("Helvetica", 10, "bold"))
        lbl.pack(anchor="w", padx=15, pady=15)

        frame = ttk.Frame(tab)
        frame.pack(fill="x", padx=15)

        self.folder_path_var = tk.StringVar()
        self.folder_entry = ttk.Entry(frame, textvariable=self.folder_path_var, width=48)
        self.folder_entry.pack(side="left", padx=(0, 10), ipady=3)

        btn_browse = ttk.Button(frame, text="Browse...", command=self.browse_folder)
        btn_browse.pack(side="left")

        btn_convert = ttk.Button(tab, text="Convert All Datasets", command=self.convert_batch_folder)
        btn_convert.pack(pady=40, ipadx=15, ipady=3)

    def browse_file(self):
        filename = filedialog.askopenfilename(
            title="Open XRD Track Target",
            filetypes=[
                ("XRD Data Configurations", ("*.csv", "*.xrdml")),
                ("CSV Formats", "*.csv"),
                ("Native XRDML Xml", "*.xrdml"),
                ("All Files", "*.*"),
            ],
        )
        if filename:
            self.file_path_var.set(filename)

    def browse_folder(self):
        directory = filedialog.askdirectory(title="Locate Batch Run Repository Directory Target")
        if directory:
            self.folder_path_var.set(directory)

    def convert_single_file(self):
        file_path = self.file_path_var.get()
        if not file_path or not os.path.isfile(file_path):
            messagebox.showerror("System Error", "Please select a valid source file first.")
            return

        dir_name = os.path.dirname(file_path)
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        output_file = os.path.join(dir_name, f"clean_{base_name}.csv")

        success, msg = process_xrd_data(file_path, output_file)
        if success:
            params = extract_experimental_parameters(file_path)
            self.param_text.config(state="normal")
            self.param_text.delete("1.0", tk.END)

            summary_text = f"File processed: {os.path.basename(file_path)}\n" + "=" * 50 + "\n"
            if params:
                for k, v in params.items():
                    summary_text += f"{k:<25}: {v}\n"
            else:
                summary_text += "No experimental parameter metadata found."

            self.param_text.insert("1.0", summary_text)
            self.param_text.config(state="disabled")
            messagebox.showinfo("Operation Complete", f"Data normalized successfully:\n{output_file}")
        else:
            messagebox.showerror("Parser Exception Encountered", msg)

    def convert_batch_folder(self):
        folder_path = self.folder_path_var.get()
        if not folder_path or not os.path.isdir(folder_path):
            messagebox.showerror("Validation Error", "Verify the selected folder path.")
            return

        files = list_xrd_files(folder_path)
        if not files:
            messagebox.showwarning("Empty Target", "No matching .csv or .xrdml files found.")
            return

        output_folder = os.path.join(folder_path, "processed_xrd_data")
        os.makedirs(output_folder, exist_ok=True)

        success_count = 0
        errors = []
        for f in files:
            b_name = os.path.splitext(os.path.basename(f))[0]
            out = os.path.join(output_folder, f"clean_{b_name}.csv")
            ok, err = process_xrd_data(f, out)
            if ok:
                success_count += 1
            else:
                errors.append(f"{os.path.basename(f)}: {err}")

        summary = f"Successfully structured {success_count} / {len(files)} records.\nLocation: {output_folder}"
        if errors:
            summary += "\n\nFailed:\n" + "\n".join(errors[:10])
        messagebox.showinfo("Processing Complete", summary)


if __name__ == "__main__":
    root = tk.Tk()
    app = XRDConverterGUI(root)
    root.mainloop()
