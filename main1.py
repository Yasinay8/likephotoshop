import tkinter as tk
from tkinter import (filedialog, simpledialog, messagebox, IntVar, StringVar)
import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import random
import os
import traceback
import math

# ---------- GELİŞMİŞ FİLTRE YARDIMCI FONKSİYONLAR ----------
def filter_mean(img, k):
    return cv2.blur(img, (k, k))
def filter_median(img, k):
    return cv2.medianBlur(img, k)
def filter_gauss(img, k, sigma):
    return cv2.GaussianBlur(img, (k, k), sigma)
def filter_conservative(img, k):
    def cons_filter_2d(img, size):
        padded = np.pad(img, size//2, mode='edge')
        out = img.copy()
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                region = padded[i:i+size, j:j+size]
                min_v = np.min(region)
                max_v = np.max(region)
                v = img[i, j]
                if v < min_v: v = min_v
                elif v > max_v: v = max_v
                out[i, j] = v
        return out
    if len(img.shape)==3:
        chans = cv2.split(img)
        outch = [cons_filter_2d(ch, k) for ch in chans]
        return cv2.merge(outch)
    else:
        return cons_filter_2d(img, k)
def filter_crimmins(img):
    # Basit Crimmins speckle reduction (sadece gri için!)
    if len(img.shape)==3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.int16)
    for _ in range(2):
        # Increase pass
        for d in [(0,1),(1,0),(1,1),(-1,1)]:
            shifted = np.roll(np.roll(img, d[0], axis=0), d[1], axis=1)
            mask = img < shifted
            img[mask] += 1
        # Decrease pass
        for d in [(0,1),(1,0),(1,1),(-1,1)]:
            shifted = np.roll(np.roll(img, d[0], axis=0), d[1], axis=1)
            mask = img > shifted
            img[mask] -= 1
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img

# Frekans domain filtre yardımcıları
def butterworth_filter(shape, d0, n, type='low', band=None):
    P, Q = shape
    u = np.arange(0, P) - P//2
    v = np.arange(0, Q) - Q//2
    V, U = np.meshgrid(v, u)
    D = np.sqrt(U**2 + V**2)
    if type == 'low':
        H = 1 / (1 + (D / d0)**(2*n))
    elif type == 'high':
        H = 1 / (1 + (d0 / D)**(2*n))
    elif type == 'bandpass':
        D0, D1 = band
        H = 1 / (1 + ((D*D - D0*D0)/(D*D - D1*D1 + 1e-5))**(2*n))
    elif type == 'bandstop':
        D0, D1 = band
        H = 1 - 1 / (1 + ((D*D - D0*D0)/(D*D - D1*D1 + 1e-5))**(2*n))
    return H

def gaussian_filter_freq(shape, d0, type='low'):
    P, Q = shape
    u = np.arange(0, P) - P//2
    v = np.arange(0, Q) - Q//2
    V, U = np.meshgrid(v, u)
    D2 = U**2 + V**2
    if type=='low':
        H = np.exp(-D2/(2*d0**2))
    else:
        H = 1-np.exp(-D2/(2*d0**2))
    return H

def apply_freq_filter(img, H):
    # Kanal bazlı uygula
    def _apply(gray):
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        G = fshift * H
        gshift = np.fft.ifftshift(G)
        res = np.fft.ifft2(gshift)
        return np.clip(np.abs(res), 0, 255).astype(np.uint8)
    if len(img.shape)==2:
        return _apply(img)
    else:
        chans = cv2.split(img)
        outch = [_apply(ch) for ch in chans]
        return cv2.merge(outch)

def filter_homomorphic(img, gamma, c, yh, yl):
    # Sadece gri
    if len(img.shape)==3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)+1
    img_log = np.log(img)
    M, N = img.shape
    y, x = np.ogrid[:M, :N]
    cy, cx = M//2, N//2
    D2 = (y-cy)**2 + (x-cx)**2
    D0 = 30
    H = (yh-yl)*(1-np.exp(-c*D2/(D0**2)))+yl
    H = H**gamma
    img_fft = np.fft.fft2(img_log)
    img_fftshift = np.fft.fftshift(img_fft)
    img_filt = img_fftshift * H
    img_ifft = np.fft.ifft2(np.fft.ifftshift(img_filt))
    img_exp = np.exp(np.real(img_ifft))
    img_exp = np.clip(img_exp,0,255).astype(np.uint8)
    return img_exp

# ---------- ANA UYGULAMA SINIFI BAŞLANGIÇ ----------
class ImageProcessorApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("YaY Görüntü İşleme Editörü v2.5")
        self.state('zoomed')
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")
        self.image_original = None; self.image_display = None; self.image_tk = None
        self.image_on_canvas = None; self.second_image = None; self.histogram_window = None
        self.properties_window = None; self.current_file_path = None
        self.selection_mode = None
        self.roi_start_x = None; self.roi_start_y = None; self.roi_current_x = None
        self.roi_current_y = None; self.roi_end_x = None; self.roi_end_y = None
        self.roi_shape_id = None; self.polygon_points_canvas = []; self.polygon_preview_lines = []
        self.perspective_points_canvas = []; self.perspective_point_markers = []
        self.shape_defined = False
        self.current_action_category = tk.StringVar(value="")
        self.logo_tk = None
        self.top_bar_frame = ctk.CTkFrame(self, height=40, corner_radius=0)
        self.top_bar_frame.pack(side=tk.TOP, fill=tk.X, padx=0, pady=0)
        self.open_button = ctk.CTkButton(self.top_bar_frame, text="Aç", width=60, command=self.open_image); self.open_button.pack(side=tk.LEFT, padx=(10, 5), pady=5)
        self.save_button = ctk.CTkButton(self.top_bar_frame, text="Kaydet", width=70, command=self.save_image); self.save_button.pack(side=tk.LEFT, padx=5, pady=5)
        self.categories = ["Düzenle", "Seçim", "İşlemler"]
        self.category_segmented_button = ctk.CTkSegmentedButton(self.top_bar_frame, values=self.categories, command=self._update_action_buttons, variable=self.current_action_category); self.category_segmented_button.pack(side=tk.LEFT, padx=10, pady=5); self.category_segmented_button.set("")
        self.action_frame = ctk.CTkFrame(self, height=40, fg_color="transparent")
        self.action_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(0, 5))
        self.action_buttons = {}
        self.image_frame = ctk.CTkFrame(self, corner_radius=5);
        canvas_bg_color = self._apply_appearance_mode(ctk.ThemeManager.theme["CTkFrame"]["fg_color"]); self.image_canvas = tk.Canvas(self.image_frame, bg=canvas_bg_color, cursor="arrow", highlightthickness=0); self.image_canvas.pack(fill=tk.BOTH, expand=True)
        self.image_canvas.bind("<ButtonPress-1>", self.on_mouse_press); self.image_canvas.bind("<B1-Motion>", self.on_mouse_drag); self.image_canvas.bind("<ButtonRelease-1>", self.on_mouse_release); self.image_canvas.bind("<ButtonPress-3>", self.on_right_click); self.image_canvas.bind("<Configure>", self.resize_canvas)
        self.welcome_frame = ctk.CTkFrame(self, corner_radius=0)
        self.welcome_frame.pack(fill=tk.BOTH, expand=True)
        self.show_welcome_screen()

    def _apply_appearance_mode(self, color_tuple):
        if isinstance(color_tuple, str): return color_tuple
        elif isinstance(color_tuple, tuple) and len(color_tuple) == 2:
            return color_tuple[0] if ctk.get_appearance_mode() == "Light" else color_tuple[1]
        return "#333333"
    def show_welcome_screen(self):
        for widget in self.welcome_frame.winfo_children(): widget.destroy()
        try:
            logo_path = "logo.png"
            if os.path.exists(logo_path):
                pil_image = Image.open(logo_path)
                pil_image.thumbnail((500, 500), Image.Resampling.LANCZOS)
                self.logo_tk = ImageTk.PhotoImage(pil_image)
                logo_label = ctk.CTkLabel(self.welcome_frame, image=self.logo_tk, text="")
                logo_label.pack(pady=(max(50, self.winfo_height() // 4 - 100), 20))
            else: ctk.CTkLabel(self.welcome_frame, text="").pack(pady=(max(50, self.winfo_height() // 4 - 100), 20))
        except: ctk.CTkLabel(self.welcome_frame, text="").pack(pady=(max(50, self.winfo_height() // 4 - 100), 20))
        welcome_label = ctk.CTkLabel(self.welcome_frame, text="Görüntü İşleme Editörüne Hoş Geldiniz!", font=ctk.CTkFont(size=24, weight="bold")); welcome_label.pack(pady=10)
        open_button_welcome = ctk.CTkButton(self.welcome_frame, text="Resim Aç", width=200, height=50, font=ctk.CTkFont(size=16), command=self.open_image); open_button_welcome.pack(pady=20)
    def _update_action_buttons(self, selected_category):
        for widget in self.action_frame.winfo_children(): widget.destroy()
        button_configs = []
        if selected_category == "Düzenle": button_configs = [("Parlaklık/Kontrast", self.adjust_brightness_contrast), ("Negatif", self.apply_negative), ("Gri Tonlama", self.apply_grayscale), ("Renk Kanalları", self.show_color_channels)]
        elif selected_category == "Seçim": button_configs = [("Dikdörtgen", lambda: self.start_selection('rectangle')), ("Daire", lambda: self.start_selection('circle')), ("Elips", lambda: self.start_selection('ellipse')), ("Çokgen", lambda: self.start_selection('polygon')), ("Perspektif Nokta", lambda: self.start_selection('perspective')), ("Kırp/Maskele", self.crop_to_selection), ("İptal Et", self.cancel_selection)]
        elif selected_category == "İşlemler":
            button_configs = [
                ("Eşikleme", self.apply_thresholding),
                ("Geometrik", self.apply_geometric_transformations),
                ("Filtreler", self.apply_filters),
                ("Gelişmiş Filtreler", self.apply_advanced_filters),
                ("Kenar Bulma", self.apply_edge_detection),
                ("Morfoloji", self.apply_morphology),
                ("Aritmetik", self.apply_arithmetic_operations),
                ("Mantıksal", self.apply_logical_operations),
                ("Arkaplan Çıkar", self.apply_background_subtraction),
            ]
        for text, cmd in button_configs: btn = ctk.CTkButton(self.action_frame, text=text, command=cmd, width=110); btn.pack(side=tk.LEFT, padx=5, pady=5)

    # ------ (BURAYA KADAR SENİN ANA UYGULAMANIN DEVAMI) ------
    # (Buradan sonra gelişmiş filtre penceresi)
    def apply_advanced_filters(self):
        if self.image_display is None:
            messagebox.showwarning("Uyarı", "Önce resim açın."); return
        res = self._create_properties_window("Gelişmiş Filtreler")
        if res[0] is None: return
        original_for_preview, options_frame, params_frame, button_frame = res

        filter_names = [
            "Ortalama (Mean)", "Medyan", "Gauss", "Konservatif", "Crimmins Speckle",
            "Fourier LPF", "Fourier HPF", "Butterworth LPF", "Butterworth HPF",
            "Gaussian LPF", "Gaussian HPF", "Homomorfik"
        ]
        filter_type = tk.StringVar(value=filter_names[0])
        temp_image = self.image_display.copy()

        ctk.CTkLabel(options_frame, text="Filtre:").pack(side=tk.LEFT, padx=5)
        ctk.CTkOptionMenu(options_frame, variable=filter_type, values=filter_names, command=lambda _: update_ui()).pack(side=tk.LEFT, padx=5)

        size_frame = ctk.CTkFrame(params_frame, fg_color="transparent")
        ctk.CTkLabel(size_frame, text="Kernel (tek):").pack(side=tk.LEFT)
        size_entry = ctk.CTkEntry(size_frame, width=60); size_entry.pack(side=tk.LEFT, padx=5); size_entry.insert(0, "5")
        sigma_frame = ctk.CTkFrame(params_frame, fg_color="transparent")
        ctk.CTkLabel(sigma_frame, text="Sigma:").pack(side=tk.LEFT)
        sigma_entry = ctk.CTkEntry(sigma_frame, width=60); sigma_entry.pack(side=tk.LEFT, padx=5); sigma_entry.insert(0, "1.0")
        butter_frame = ctk.CTkFrame(params_frame, fg_color="transparent")
        ctk.CTkLabel(butter_frame, text="Kesim F. (D0):").pack(side=tk.LEFT)
        butter_d0 = ctk.CTkEntry(butter_frame, width=60); butter_d0.pack(side=tk.LEFT, padx=5); butter_d0.insert(0, "30")
        ctk.CTkLabel(butter_frame, text="Düzen (n):").pack(side=tk.LEFT, padx=8)
        butter_n = ctk.CTkEntry(butter_frame, width=60); butter_n.pack(side=tk.LEFT, padx=5); butter_n.insert(0, "2")
        homo_frame = ctk.CTkFrame(params_frame, fg_color="transparent")
        ctk.CTkLabel(homo_frame, text="Gamma (γ):").pack(side=tk.LEFT)
        gamma_entry = ctk.CTkEntry(homo_frame, width=60); gamma_entry.pack(side=tk.LEFT, padx=5); gamma_entry.insert(0, "1.5")
        ctk.CTkLabel(homo_frame, text="c:").pack(side=tk.LEFT, padx=5)
        c_entry = ctk.CTkEntry(homo_frame, width=60); c_entry.pack(side=tk.LEFT, padx=5); c_entry.insert(0, "1.0")
        ctk.CTkLabel(homo_frame, text="Yüksek (yh):").pack(side=tk.LEFT, padx=5)
        yh_entry = ctk.CTkEntry(homo_frame, width=60); yh_entry.pack(side=tk.LEFT, padx=5); yh_entry.insert(0, "2.0")
        ctk.CTkLabel(homo_frame, text="Düşük (yl):").pack(side=tk.LEFT, padx=5)
        yl_entry = ctk.CTkEntry(homo_frame, width=60); yl_entry.pack(side=tk.LEFT, padx=5); yl_entry.insert(0, "0.5")

        all_frames = {
            "Ortalama (Mean)": [size_frame],
            "Medyan": [size_frame],
            "Gauss": [size_frame, sigma_frame],
            "Konservatif": [size_frame],
            "Crimmins Speckle": [],
            "Fourier LPF": [butter_frame],
            "Fourier HPF": [butter_frame],
            "Butterworth LPF": [butter_frame],
            "Butterworth HPF": [butter_frame],
            "Gaussian LPF": [butter_frame],
            "Gaussian HPF": [butter_frame],
            "Homomorfik": [homo_frame]
        }
        def update_ui():
            [f.pack_forget() for fs in all_frames.values() for f in fs]
            choice = filter_type.get()
            for f in all_frames.get(choice, []): f.pack(fill=tk.X, pady=3)
            self.display_image(original_for_preview)
        def apply_preview():
            nonlocal temp_image
            img = original_for_preview.copy()
            ftype = filter_type.get()
            try:
                k = int(size_entry.get()) if size_entry.get() else 3
                k = max(1, k | 1)
                sigma = float(sigma_entry.get()) if sigma_entry.get() else 1.0
                d0 = int(butter_d0.get()) if butter_d0.get() else 30
                n = int(butter_n.get()) if butter_n.get() else 2
                gamma = float(gamma_entry.get()) if gamma_entry.get() else 1.5
                c_val = float(c_entry.get()) if c_entry.get() else 1.0
                yh = float(yh_entry.get()) if yh_entry.get() else 2.0
                yl = float(yl_entry.get()) if yl_entry.get() else 0.5
                if ftype == "Ortalama (Mean)": temp_image = filter_mean(img, k)
                elif ftype == "Medyan": temp_image = filter_median(img, k)
                elif ftype == "Gauss": temp_image = filter_gauss(img, k, sigma)
                elif ftype == "Konservatif": temp_image = filter_conservative(img, k)
                elif ftype == "Crimmins Speckle": temp_image = filter_crimmins(img)
                elif ftype in ["Fourier LPF","Fourier HPF"]:
                    H = butterworth_filter(img.shape[:2], d0, n, type='low' if "LPF" in ftype else 'high')
                    temp_image = apply_freq_filter(img, H)
                elif ftype in ["Butterworth LPF","Butterworth HPF"]:
                    H = butterworth_filter(img.shape[:2], d0, n, type='low' if "LPF" in ftype else 'high')
                    temp_image = apply_freq_filter(img, H)
                elif ftype in ["Gaussian LPF","Gaussian HPF"]:
                    H = gaussian_filter_freq(img.shape[:2], d0, type='low' if "LPF" in ftype else 'high')
                    temp_image = apply_freq_filter(img, H)
                elif ftype == "Homomorfik":
                    temp_image = filter_homomorphic(img, gamma, c_val, yh, yl)
                self.display_image(temp_image)
            except Exception as e:
                print(traceback.format_exc())
                messagebox.showerror("Hata", f"Filtre hatası: {e}")
        def apply_and_close():
            apply_preview(); self.image_display = temp_image; self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window=None
        def cancel():
            self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window=None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel, apply_preview)
        update_ui()
    def display_image(self, img_np_to_display):
        if img_np_to_display is None:
            if self.image_on_canvas: self.image_canvas.delete(self.image_on_canvas); self.image_on_canvas = None
            if self.image_frame.winfo_ismapped(): self.image_frame.pack_forget()
            if not self.welcome_frame.winfo_ismapped(): self.welcome_frame.pack(fill=tk.BOTH, expand=True)
            self.show_welcome_screen(); return
        try:
            if self.welcome_frame.winfo_ismapped(): self.welcome_frame.pack_forget()
            if not self.image_frame.winfo_ismapped(): self.image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0,10))
            if len(img_np_to_display.shape) == 2: img_display_bgr = cv2.cvtColor(img_np_to_display, cv2.COLOR_GRAY2BGR)
            else: img_display_bgr = img_np_to_display
            img_rgb = cv2.cvtColor(img_display_bgr, cv2.COLOR_BGR2RGB); img_pil = Image.fromarray(img_rgb)
            canvas_width = self.image_canvas.winfo_width(); canvas_height = self.image_canvas.winfo_height()
            if canvas_width > 1 and canvas_height > 1: img_pil.thumbnail((canvas_width - 10, canvas_height - 10), Image.Resampling.LANCZOS)
            self.image_tk = ImageTk.PhotoImage(img_pil)
            if self.image_on_canvas: self.image_canvas.delete(self.image_on_canvas)
            x_pos = max(5, (canvas_width - self.image_tk.width()) // 2); y_pos = max(5, (canvas_height - self.image_tk.height()) // 2)
            canvas_bg_color = self._apply_appearance_mode(ctk.ThemeManager.theme["CTkFrame"]["fg_color"]); self.image_canvas.config(bg=canvas_bg_color)
            self.image_on_canvas = self.image_canvas.create_image(x_pos, y_pos, anchor=tk.NW, image=self.image_tk)
            if self.roi_shape_id: self.image_canvas.tag_raise(self.roi_shape_id)
            for line_id in self.polygon_preview_lines: self.image_canvas.tag_raise(line_id)
            for marker_id in self.perspective_point_markers: self.image_canvas.tag_raise(marker_id)
            self.image_canvas.config(scrollregion=self.image_canvas.bbox(tk.ALL))
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Görüntüleme Hatası", f"Resim gösterilirken hata: {e}")

    def resize_canvas(self, event=None):
        if self.image_frame.winfo_ismapped() and self.image_display is not None: self.display_image(self.image_display)
        elif self.welcome_frame.winfo_ismapped() and not self.image_display: self.show_welcome_screen()

    def _create_properties_window(self, title):
        if self.properties_window and self.properties_window.winfo_exists(): self.properties_window.lift(); return None, None, None, None
        if self.image_display is None: messagebox.showwarning("Uyarı", "İşlem için geçerli bir resim yok."); return None, None, None, None
        self.properties_window = ctk.CTkToplevel(self); self.properties_window.title(title); self.properties_window.transient(self); self.properties_window.resizable(False, False); self.properties_window.grab_set()
        original_for_preview = self.image_display.copy()
        main_frame = ctk.CTkFrame(self.properties_window); main_frame.pack(padx=10, pady=10, fill="both", expand=True)
        options_frame = ctk.CTkFrame(main_frame, fg_color="transparent"); options_frame.pack(pady=5, fill="x")
        params_container_frame = ctk.CTkFrame(main_frame, fg_color="transparent"); params_container_frame.pack(pady=5, fill="x", expand=True)
        button_frame = ctk.CTkFrame(main_frame, fg_color="transparent"); button_frame.pack(pady=(10, 5), fill="x")
        return original_for_preview, options_frame, params_container_frame, button_frame

    def _add_apply_cancel_buttons(self, button_frame, apply_cmd, cancel_cmd, preview_cmd=None):
        if preview_cmd: ctk.CTkButton(button_frame, text="Önizle", command=preview_cmd).pack(side=tk.LEFT, padx=5, pady=5, expand=True)
        ctk.CTkButton(button_frame, text="Uygula", command=apply_cmd).pack(side=tk.LEFT, padx=5, pady=5, expand=True)
        ctk.CTkButton(button_frame, text="İptal", command=cancel_cmd, fg_color="gray").pack(side=tk.LEFT, padx=5, pady=5, expand=True)
        if self.properties_window: self.properties_window.protocol("WM_DELETE_WINDOW", cancel_cmd)
    def open_image(self):
        file_path = filedialog.askopenfilename(title="Resim Seç", filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("Tüm Dosyalar", "*.*")])
        if not file_path: return
        self.current_file_path = file_path; print(f"--- Açılmaya Çalışılan Dosya Yolu: {file_path}")
        try:
            pil_img = Image.open(file_path); pil_img.verify(); pil_img = Image.open(file_path); img_rgb = pil_img.convert('RGB'); img = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR); assert img is not None, "Dosya okunamadı."
            self.image_original = img.copy(); self.image_display = img.copy()
            if self.welcome_frame.winfo_ismapped(): self.welcome_frame.pack_forget()
            if not self.image_frame.winfo_ismapped(): self.image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0,10))
            self.display_image(self.image_display)
            self.title(f"Editör - {os.path.basename(file_path)}"); self.cancel_selection()
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Resim açılırken hata: {e}")
    def save_image(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Kaydedilecek resim yok."); return
        initial_filename = os.path.basename(self.current_file_path) if self.current_file_path else "islenmis.png"; initial_dir = os.path.dirname(self.current_file_path) if self.current_file_path else "."
        file_path = filedialog.asksaveasfilename(title="Resmi Kaydet", initialfile=initial_filename, initialdir=initial_dir, defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp"), ("TIFF", "*.tiff")])
        if not file_path: return
        try: cv2.imwrite(file_path, self.image_display); messagebox.showinfo("Başarılı", f"Kaydedildi:\n{file_path}")
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Resim kaydetme hatası: {e}")
    def adjust_brightness_contrast(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        res = self._create_properties_window("Parlaklık / Kontrast");
        if res[0] is None: return
        original_for_preview, options_frame, params_frame, button_frame = res
        temp_image = self.image_display.copy()
        ctk.CTkLabel(params_frame, text="Parlaklık (-100..100):").grid(row=0, column=0, sticky="w", pady=5, padx=5); bs = ctk.CTkSlider(params_frame, from_=-100, to=100, number_of_steps=200, command=lambda e: apply_preview()); bs.set(0); bs.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        ctk.CTkLabel(params_frame, text="Kontrast (0.1..3.0):").grid(row=1, column=0, sticky="w", pady=5, padx=5); cs = ctk.CTkSlider(params_frame, from_=0.1, to=3.0, number_of_steps=29, command=lambda e: apply_preview()); cs.set(1.0); cs.grid(row=1, column=1, padx=5, pady=5, sticky="ew"); params_frame.columnconfigure(1, weight=1)
        def apply_preview(event=None): nonlocal temp_image; b = bs.get(); c = cs.get(); temp_image = cv2.convertScaleAbs(original_for_preview, alpha=c, beta=b); self.display_image(temp_image)
        def apply_and_close(): apply_preview(); self.image_display = temp_image; self.properties_window.destroy(); self.properties_window = None
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel, apply_preview)
    def apply_negative(self):
        if self.image_display is None: return
        if len(self.image_display.shape) == 2: self.image_display = 255 - self.image_display
        else: self.image_display = cv2.bitwise_not(self.image_display)
        self.display_image(self.image_display); self.cancel_selection()
    def apply_grayscale(self):
        if self.image_display is None: return
        if len(self.image_display.shape) == 2: messagebox.showinfo("Bilgi", "Resim zaten gri."); return
        self.image_display = cv2.cvtColor(self.image_display, cv2.COLOR_BGR2GRAY); self.display_image(self.image_display); self.cancel_selection()
    def show_color_channels(self):
        if self.image_display is None: return
        img_to_split = self.image_display
        if len(img_to_split.shape) < 3:
             if self.image_original is not None and len(self.image_original.shape) == 3: img_to_split = self.image_original
             else: messagebox.showwarning("Uyarı", "Gri resimlerin kanalları ayrılamaz."); return
        try: b, g, r = cv2.split(img_to_split); zeros = np.zeros_like(b); cv2.imshow("Mavi Kanal (B)", cv2.merge([b, zeros, zeros])); cv2.imshow("Yeşil Kanal (G)", cv2.merge([zeros, g, zeros])); cv2.imshow("Kırmızı Kanal (R)", cv2.merge([zeros, zeros, r]))
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Kanallar hatası: {e}")
    def start_selection(self, mode):
        if self.image_display is None: return
        self.cancel_selection(); self.selection_mode = mode; self.shape_defined = False; self.image_canvas.config(cursor="cross")
        mode_map = {'rectangle':'Dikdörtgen', 'circle':'Daire', 'ellipse':'Elips', 'polygon':'Çokgen', 'perspective': 'Perspektif Noktaları'}
        info_text = f"{mode_map.get(mode, 'Bilinmeyen')} seçim modu aktif.\n"
        if mode == 'rectangle': info_text += "Köşeden köşeye sürükleyin."
        elif mode == 'circle': info_text += "Merkeze tıklayın, yarıçap için sürükleyin."
        elif mode == 'ellipse': info_text += "Sınırlayıcı dikdörtgeni sürükleyin."
        elif mode == 'polygon': info_text += "Köşeleri sol tıklayarak ekleyin. Bitirmek için sağ tıklayın."
        elif mode == 'perspective': info_text += "Düzeltilecek 4 köşeyi tıklayın.\n4. noktadan sonra işlem otomatik uygulanır." # Değişti
        messagebox.showinfo("Seçim Modu", info_text)
    def cancel_selection(self):
         self.selection_mode = None; self.shape_defined = False; self.image_canvas.config(cursor="arrow")
         if self.roi_shape_id: self.image_canvas.delete(self.roi_shape_id); self.roi_shape_id = None
         for line_id in self.polygon_preview_lines: self.image_canvas.delete(line_id)
         for marker_id in self.perspective_point_markers: self.image_canvas.delete(marker_id)
         self.polygon_preview_lines = []; self.polygon_points_canvas = []; self.perspective_points_canvas = []; self.perspective_point_markers = []
         self.roi_start_x = None; self.roi_start_y = None; self.roi_current_x = None; self.roi_current_y = None; self.roi_end_x = None; self.roi_end_y = None
    def on_mouse_press(self, event):
        if not self.selection_mode or self.image_display is None: return
        cx = self.image_canvas.canvasx(event.x); cy = self.image_canvas.canvasy(event.y)
        if self.selection_mode in ['rectangle', 'circle', 'ellipse']: self.roi_start_x = cx; self.roi_start_y = cy; self.roi_current_x = cx; self.roi_current_y = cy; self.shape_defined = False; (self.image_canvas.delete(self.roi_shape_id) if self.roi_shape_id else None); self.roi_shape_id = None
        elif self.selection_mode == 'polygon':
            self.polygon_points_canvas.append((cx, cy)); self.shape_defined = False
            if len(self.polygon_points_canvas) > 1: px, py = self.polygon_points_canvas[-2]; line_id = self.image_canvas.create_line(px, py, cx, cy, fill="red", width=2); self.polygon_preview_lines.append(line_id)
            if len(self.polygon_points_canvas) == 1: self.roi_shape_id = self.image_canvas.create_oval(cx-3, cy-3, cx+3, cy+3, fill="red", outline="red")
        elif self.selection_mode == 'perspective':
             print(f"Perspektif nokta tıklandı: ({cx}, {cy})") # Debug
             if len(self.perspective_points_canvas) < 4:
                 self.perspective_points_canvas.append((cx, cy))
                 print(f"Eklenen noktalar: {self.perspective_points_canvas}") # Debug
                 marker_id = self.image_canvas.create_oval(cx-4, cy-4, cx+4, cy+4, fill="cyan", outline="blue", width=2); self.perspective_point_markers.append(marker_id)
                 print(f"Marker {marker_id} oluşturuldu.") # Debug
                 if len(self.perspective_points_canvas) == 4:
                     print("4 nokta seçildi, perspektif uygulanıyor...") # Debug
                     self.shape_defined = True; self.image_canvas.config(cursor="arrow")
                     self.apply_perspective_transform() # Otomatik uygula
             else: messagebox.showwarning("Uyarı", "Zaten 4 nokta seçili. Sıfırlamak için 'Seçimi İptal Et' kullanın.")
    def on_mouse_drag(self, event):
        if self.selection_mode not in ['rectangle', 'circle', 'ellipse'] or self.roi_start_x is None: return
        self.roi_current_x = self.image_canvas.canvasx(event.x); self.roi_current_y = self.image_canvas.canvasy(event.y)
        if self.roi_shape_id: self.image_canvas.delete(self.roi_shape_id)
        sx, sy = self.roi_start_x, self.roi_start_y; cx, cy = self.roi_current_x, self.roi_current_y
        if self.selection_mode == 'rectangle': self.roi_shape_id = self.image_canvas.create_rectangle(sx, sy, cx, cy, outline="red", dash=(4, 2), width=2)
        elif self.selection_mode == 'circle': radius = math.sqrt((cx - sx)**2 + (cy - sy)**2); self.roi_shape_id = self.image_canvas.create_oval(sx-radius, sy-radius, sx+radius, sy+radius, outline="red", dash=(4, 2), width=2)
        elif self.selection_mode == 'ellipse': self.roi_shape_id = self.image_canvas.create_oval(sx, sy, cx, cy, outline="red", dash=(4, 2), width=2)
    def on_mouse_release(self, event):
        if self.selection_mode not in ['rectangle', 'circle', 'ellipse'] or self.roi_start_x is None: return
        self.roi_end_x = self.image_canvas.canvasx(event.x); self.roi_end_y = self.image_canvas.canvasy(event.y)
        if abs(self.roi_end_x - self.roi_start_x) < 5 or abs(self.roi_end_y - self.roi_start_y) < 5: self.cancel_selection(); return
        self.shape_defined = True; self.image_canvas.config(cursor="arrow"); messagebox.showinfo("Seçim Tamamlandı", f"{self.selection_mode} alanı belirlendi.")
    def on_right_click(self, event):
        if self.selection_mode == 'polygon' and len(self.polygon_points_canvas) >= 3:
            px1, py1 = self.polygon_points_canvas[-1]; px0, py0 = self.polygon_points_canvas[0]; line_id = self.image_canvas.create_line(px1, py1, px0, py0, fill="red", width=2); self.polygon_preview_lines.append(line_id)
            if self.roi_shape_id: self.image_canvas.delete(self.roi_shape_id); self.roi_shape_id = None
            self.shape_defined = True; self.image_canvas.config(cursor="arrow"); messagebox.showinfo("Seçim Tamamlandı", "Çokgen alanı belirlendi.")
    def map_canvas_to_image_coords(self, canvas_coords):
        if not self.image_on_canvas or self.image_original is None or self.image_tk is None: return None
        try:
            canvas_img_info = self.image_canvas.coords(self.image_on_canvas); assert canvas_img_info, "Canvas resim koordinatları boş."
            canvas_img_x0 = canvas_img_info[0]; canvas_img_y0 = canvas_img_info[1]; disp_w = self.image_tk.width(); disp_h = self.image_tk.height(); assert disp_w > 0 and disp_h > 0, "Görüntülenen boyutlar sıfır."
            orig_h, orig_w = self.image_original.shape[:2]; scale_x = orig_w / disp_w; scale_y = orig_h / disp_h
            image_coords = [(max(0, min(orig_w - 1, int((cx - canvas_img_x0) * scale_x))), max(0, min(orig_h - 1, int((cy - canvas_img_y0) * scale_y)))) for cx, cy in canvas_coords]
            return image_coords
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Koordinat Hatası", f"Koordinat çevirme hatası: {e}"); return None
    def crop_to_selection(self):
        if self.image_original is None or not self.shape_defined or not self.selection_mode: messagebox.showwarning("Uyarı", "Önce resim açın ve bir alan seçip tamamlayın."); return
        if self.selection_mode == 'perspective': messagebox.showwarning("Uyarı", "Perspektif seçimi kırpılamaz."); return # Perspektif kırpma yok
        if not self.image_on_canvas: messagebox.showerror("Hata", "Canvas'ta resim yok."); return
        try:
            orig_h, orig_w = self.image_original.shape[:2]; mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            if self.selection_mode == 'rectangle': coords_canvas = [(min(self.roi_start_x, self.roi_end_x), min(self.roi_start_y, self.roi_end_y)), (max(self.roi_start_x, self.roi_end_x), max(self.roi_start_y, self.roi_end_y))]; coords_img = self.map_canvas_to_image_coords(coords_canvas); assert coords_img, "Dikdörtgen koordinatları çevrilemedi."; cv2.rectangle(mask, coords_img[0], coords_img[1], 255, -1)
            elif self.selection_mode == 'circle': center_canvas = [(self.roi_start_x, self.roi_start_y)]; radius_canvas = math.sqrt((self.roi_current_x - self.roi_start_x)**2 + (self.roi_current_y - self.roi_start_y)**2); center_img = self.map_canvas_to_image_coords(center_canvas); assert center_img, "Daire merkezi çevrilemedi."; scale_x = orig_w / self.image_tk.width(); radius_img = int(radius_canvas * scale_x); assert radius_img > 0, "Daire yarıçapı sıfır."; cv2.circle(mask, center_img[0], radius_img, 255, -1)
            elif self.selection_mode == 'ellipse': coords_canvas = [(min(self.roi_start_x, self.roi_end_x), min(self.roi_start_y, self.roi_end_y)), (max(self.roi_start_x, self.roi_end_x), max(self.roi_start_y, self.roi_end_y))]; coords_img = self.map_canvas_to_image_coords(coords_canvas); assert coords_img, "Elips koordinatları çevrilemedi."; pt1=coords_img[0]; pt2=coords_img[1]; center=((pt1[0]+pt2[0])//2, (pt1[1]+pt2[1])//2); axes=(abs(pt2[0]-pt1[0])//2, abs(pt2[1]-pt1[1])//2); assert axes[0]>0 and axes[1]>0, "Elips eksenleri sıfır."; cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
            elif self.selection_mode == 'polygon': coords_img = self.map_canvas_to_image_coords(self.polygon_points_canvas); assert coords_img and len(coords_img) >= 3, "Çokgen koordinatları çevrilemedi veya yetersiz nokta."; pts = np.array(coords_img, dtype=np.int32); cv2.fillPoly(mask, [pts], 255)
            else: messagebox.showwarning("Uyarı", "Bilinmeyen seçim türü."); self.cancel_selection(); return
            if len(self.image_original.shape) == 3: masked_image = cv2.bitwise_and(self.image_original, self.image_original, mask=mask)
            else: masked_image = cv2.bitwise_and(self.image_original, self.image_original, mask=mask)
            self.image_original = masked_image.copy(); self.image_display = masked_image.copy(); self.display_image(self.image_display); self.cancel_selection()
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Maskeleme hatası: {e}"); self.cancel_selection()
    def show_histogram(self, image_to_show):
        if image_to_show is None: return
        if self.histogram_window and self.histogram_window.winfo_exists(): self.histogram_window.destroy()
        self.histogram_window = ctk.CTkToplevel(self); self.histogram_window.title("Histogram"); self.histogram_window.geometry("400x350"); self.histogram_window.grab_set()
        fig = plt.figure(figsize=(5, 4)); is_gray = len(image_to_show.shape) == 2
        try:
            if is_gray: hist = cv2.calcHist([image_to_show], [0], None, [256], [0, 256]); plt.plot(hist, color='gray'); plt.title("Gri Tonlama Histogramı")
            else: colors = ('b', 'g', 'r'); plt.title("Renkli Histogram (BGR)"); [plt.plot(cv2.calcHist([image_to_show], [i], None, [256], [0, 256]), color=col) for i, col in enumerate(colors)]; plt.legend(['Mavi', 'Yeşil', 'Kırmızı'])
            plt.xlabel("Piksel Değeri"); plt.ylabel("Piksel Sayısı"); plt.xlim([0, 256]); plt.grid(True); canvas = FigureCanvasTkAgg(fig, master=self.histogram_window); canvas.draw(); canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Histogram Hatası", f"Hata: {e}"); self.histogram_window.destroy()
    def apply_thresholding(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        res = self._create_properties_window("Eşikleme Ayarları")
        if res[0] is None: return
        original_for_preview_color, options_frame, params_container_frame, button_frame = res
        if len(self.image_display.shape) == 3: original_for_preview = cv2.cvtColor(self.image_display, cv2.COLOR_BGR2GRAY)
        else: original_for_preview = self.image_display.copy()
        temp_image = original_for_preview.copy()
        threshold_type = tk.IntVar(value=0); show_hist_var = tk.IntVar(value=0)
        ctk.CTkRadioButton(options_frame, text="Sabit Eşik", variable=threshold_type, value=0, command=lambda: update_ui()).pack(side=tk.LEFT, padx=5)
        ctk.CTkRadioButton(options_frame, text="Aralık Eşikleme", variable=threshold_type, value=1, command=lambda: update_ui()).pack(side=tk.LEFT, padx=10)
        ctk.CTkCheckBox(options_frame, text="Histogramı Göster", variable=show_hist_var, onvalue=1, offvalue=0, command=lambda: self.show_histogram(original_for_preview) if show_hist_var.get() else None).pack(side=tk.LEFT, padx=5)
        fixed_frame = ctk.CTkFrame(params_container_frame, fg_color="transparent"); range_frame = ctk.CTkFrame(params_container_frame, fg_color="transparent")
        ctk.CTkLabel(fixed_frame, text="Eşik Değeri:", width=80).grid(row=0, column=0, padx=5, pady=10, sticky="w"); fts_value_label = ctk.CTkLabel(fixed_frame, text="127", width=30); fts_value_label.grid(row=0, column=2, padx=(5,10), pady=10); fts = ctk.CTkSlider(fixed_frame, from_=0, to=255, number_of_steps=255, command=lambda v: update_fixed_value(v)); fts.set(127); fts.grid(row=0, column=1, padx=5, pady=10, sticky="ew")
        ctk.CTkLabel(range_frame, text="Alt Sınır:", width=80).grid(row=0, column=0, padx=5, pady=5, sticky="w"); lts_value_label = ctk.CTkLabel(range_frame, text="100", width=30); lts_value_label.grid(row=0, column=2, padx=(5,10), pady=5); lts = ctk.CTkSlider(range_frame, from_=0, to=255, number_of_steps=255, command=lambda v: update_range_value(v, 'lower')); lts.set(100); lts.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        ctk.CTkLabel(range_frame, text="Üst Sınır:", width=80).grid(row=1, column=0, padx=5, pady=5, sticky="w"); uts_value_label = ctk.CTkLabel(range_frame, text="200", width=30); uts_value_label.grid(row=1, column=2, padx=(5,10), pady=5); uts = ctk.CTkSlider(range_frame, from_=0, to=255, number_of_steps=255, command=lambda v: update_range_value(v, 'upper')); uts.set(200); uts.grid(row=1, column=1, padx=5, pady=5, sticky="ew")
        fixed_frame.columnconfigure(1, weight=1); range_frame.columnconfigure(1, weight=1)
        def update_fixed_value(value): fts_value_label.configure(text=f"{int(value)}"); apply_preview()
        def update_range_value(value, which):
            val_int = int(value)
            if which == 'lower': lts_value_label.configure(text=f"{val_int}"); (uts.set(val_int) or uts_value_label.configure(text=f"{val_int}")) if val_int > uts.get() else None
            else: uts_value_label.configure(text=f"{val_int}"); (lts.set(val_int) or lts_value_label.configure(text=f"{val_int}")) if val_int < lts.get() else None
            apply_preview()
        def update_ui(): fixed_frame.pack_forget(); range_frame.pack_forget(); (fixed_frame.pack(pady=5, fill="x", expand=True) if threshold_type.get() == 0 else range_frame.pack(pady=5, fill="x", expand=True)); apply_preview()
        def apply_preview(event=None):
            nonlocal temp_image
            try:
                if threshold_type.get() == 0: thresh_val = int(fts.get()); _, temp_image = cv2.threshold(original_for_preview, thresh_val, 255, cv2.THRESH_BINARY)
                else: low = int(lts.get()); high = int(uts.get()); temp_image = cv2.inRange(original_for_preview, low, max(low, high))
                self.display_image(temp_image)
            except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Eşikleme önizleme hatası: {e}")
        def close_histogram():
            if self.histogram_window and self.histogram_window.winfo_exists(): self.histogram_window.destroy(); self.histogram_window = None
        def apply_and_close(): apply_preview(); self.image_display = temp_image; self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None; close_histogram()
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None; close_histogram()
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel); update_ui()
    def apply_geometric_transformations(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        res = self._create_properties_window("Geometrik Dönüşümler");
        if res[0] is None: return
        original_for_preview, options_frame, params_container_frame, button_frame = res
        transform_type = tk.StringVar(value="Taşıma"); temp_image = self.image_display.copy()
        ctk.CTkLabel(options_frame, text="Dönüşüm Tipi:").pack(side=tk.LEFT, padx=5); transform_choices = ["Taşıma", "Aynalama", "Döndürme", "Eğme", "Büyütme/Küçültme"]; ctk.CTkOptionMenu(options_frame, variable=transform_type, values=transform_choices, command=lambda _: update_ui()).pack(side=tk.LEFT, padx=5)
        tf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(tf, text="X Ekseni:").grid(row=0, column=0, sticky="w", padx=5, pady=2); tx = ctk.CTkEntry(tf, width=100); tx.grid(row=0, column=1, padx=5, pady=2); tx.insert(0, "0"); ctk.CTkLabel(tf, text="Y Ekseni:").grid(row=1, column=0, sticky="w", padx=5, pady=2); ty = ctk.CTkEntry(tf, width=100); ty.grid(row=1, column=1, padx=5, pady=2); ty.insert(0, "0")
        mf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); mv = tk.IntVar(value=1); ctk.CTkRadioButton(mf, text="Yatay", variable=mv, value=1).pack(anchor="w"); ctk.CTkRadioButton(mf, text="Dikey", variable=mv, value=0).pack(anchor="w"); ctk.CTkRadioButton(mf, text="Her İkisi", variable=mv, value=-1).pack(anchor="w")
        rf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(rf, text="Açı:").grid(row=0, column=0, sticky="w", padx=5, pady=2); ag = ctk.CTkEntry(rf, width=100); ag.grid(row=0, column=1, padx=5, pady=2); ag.insert(0, "0"); ctk.CTkLabel(rf, text="Ölçek:").grid(row=1, column=0, sticky="w", padx=5, pady=2); sc = ctk.CTkEntry(rf, width=100); sc.grid(row=1, column=1, padx=5, pady=2); sc.insert(0, "1.0")
        shf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(shf, text="X Eğme:").grid(row=0, column=0, sticky="w", padx=5, pady=2); shx = ctk.CTkEntry(shf, width=100); shx.grid(row=0, column=1, padx=5, pady=2); shx.insert(0, "0.0"); ctk.CTkLabel(shf, text="Y Eğme:").grid(row=1, column=0, sticky="w", padx=5, pady=2); shy = ctk.CTkEntry(shf, width=100); shy.grid(row=1, column=1, padx=5, pady=2); shy.insert(0, "0.0")
        scf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(scf, text="X Ölçek:").grid(row=0, column=0, sticky="w", padx=5, pady=2); fx = ctk.CTkEntry(scf, width=100); fx.grid(row=0, column=1, padx=5, pady=2); fx.insert(0, "1.0"); ctk.CTkLabel(scf, text="Y Ölçek:").grid(row=1, column=0, sticky="w", padx=5, pady=2); fy = ctk.CTkEntry(scf, width=100); fy.grid(row=1, column=1, padx=5, pady=2); fy.insert(0, "1.0")
        all_frames = {"Taşıma": tf, "Aynalama": mf, "Döndürme": rf, "Eğme": shf, "Büyütme/Küçültme": scf}
        def update_ui(): [frame.pack_forget() for frame in all_frames.values()]; choice = transform_type.get(); frame_to_show = all_frames.get(choice); (frame_to_show.pack(fill="x") if frame_to_show else None); self.display_image(original_for_preview)
        def apply_preview():
            nonlocal temp_image; current_img = original_for_preview.copy(); rows, cols = current_img.shape[:2]; choice = transform_type.get(); result_img = current_img
            try:
                if choice == "Taşıma": tx_v = float(tx.get()); ty_v = float(ty.get()); M = np.float32([[1, 0, tx_v], [0, 1, ty_v]]); result_img = cv2.warpAffine(current_img, M, (cols, rows))
                elif choice == "Aynalama": result_img = cv2.flip(current_img, mv.get())
                elif choice == "Döndürme": angle_v=float(ag.get()); scale_v=float(sc.get()); center=(cols/2, rows/2); M=cv2.getRotationMatrix2D(center,angle_v,scale_v); result_img = cv2.warpAffine(current_img, M, (cols, rows))
                elif choice == "Eğme": shx_v=float(shx.get()); shy_v=float(shy.get()); M=np.float32([[1, shx_v, 0],[shy_v, 1, 0]]); result_img=cv2.warpAffine(current_img, M, (cols, rows))
                elif choice == "Büyütme/Küçültme": fx_v = float(fx.get()); fy_v = float(fy.get()); assert fx_v > 0 and fy_v > 0, "Ölçek faktörleri pozitif olmalı."; result_img = cv2.resize(current_img, None, fx=fx_v, fy=fy_v, interpolation=cv2.INTER_LINEAR)
                temp_image = result_img; self.display_image(temp_image)
            except ValueError: messagebox.showerror("Hata", "Geçerli sayısal değer girin."); self.display_image(original_for_preview)
            except AssertionError as ae: messagebox.showerror("Hata", str(ae)); self.display_image(original_for_preview)
            except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Dönüşüm hatası: {e}"); self.display_image(original_for_preview)
        def apply_and_close(): apply_preview(); self.image_display = temp_image; self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel, apply_preview); update_ui()
    def apply_perspective_transform(self):
        if self.image_original is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        if not (self.selection_mode == 'perspective' and len(self.perspective_points_canvas) == 4): messagebox.showwarning("Uyarı", "4 perspektif noktası henüz seçilmedi."); return
        try:
            print(f"Canvas Noktaları: {self.perspective_points_canvas}")
            pts_src_img = self.map_canvas_to_image_coords(self.perspective_points_canvas); assert pts_src_img and len(pts_src_img) == 4, "Noktalar çevrilemedi."
            print(f"Resim Noktaları (src): {pts_src_img}")
            pts_src = np.float32(pts_src_img)
            (tl, tr, br, bl) = pts_src
            widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2)); widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2)); maxWidth = max(int(widthA), int(widthB))
            heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2)); heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2)); maxHeight = max(int(heightA), int(heightB))
            assert maxWidth > 0 and maxHeight > 0, "Hesaplanan boyutlar geçersiz (0)."
            pts_dst = np.float32([[0,0],[maxWidth-1,0],[maxWidth-1,maxHeight-1],[0,maxHeight-1]])
            print(f"Hedef Noktalar (dst): {pts_dst.tolist()}"); print(f"Hedef Boyut: ({maxWidth}, {maxHeight})")
            matrix = cv2.getPerspectiveTransform(pts_src, pts_dst); print("Dönüşüm Matrisi Hesaplandı.")
            result_img = cv2.warpPerspective(self.image_original, matrix, (maxWidth, maxHeight)); print("WarpPerspective Tamamlandı.")
            self.image_original = result_img.copy(); self.image_display = result_img.copy(); self.display_image(self.image_display); self.cancel_selection(); print("Perspektif düzeltme başarıyla uygulandı.")
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Perspektif Hatası", f"Hata: {e}"); self.cancel_selection()
    def apply_filters(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        res = self._create_properties_window("Filtreler");
        if res[0] is None: return
        original_for_preview, options_frame, params_container_frame, button_frame = res
        filter_type = tk.StringVar(value="GaussianBlur"); temp_image = self.image_display.copy()
        ctk.CTkLabel(options_frame, text="Filtre Tipi:").pack(side=tk.LEFT, padx=5); filter_choices = ["GaussianBlur", "MedianBlur", "BilateralFilter", "Netleştirme (Unsharp Mask)"]; ctk.CTkOptionMenu(options_frame, variable=filter_type, values=filter_choices, command=lambda _: update_ui()).pack(side=tk.LEFT, padx=5)
        kf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); kf_label = ctk.CTkLabel(kf, text="Kernel Boyutu (tek):"); kf_label.pack(side=tk.LEFT); ke = ctk.CTkEntry(kf, width=60); ke.pack(side=tk.LEFT, padx=5); ke.insert(0, "5")
        gf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(gf, text="Sigma X:").pack(side=tk.LEFT); se = ctk.CTkEntry(gf, width=60); se.pack(side=tk.LEFT, padx=5); se.insert(0, "0")
        bf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(bf, text="Sigma Color:").pack(side=tk.LEFT); sce = ctk.CTkEntry(bf, width=60); sce.pack(side=tk.LEFT, padx=5); sce.insert(0, "75"); ctk.CTkLabel(bf, text="Sigma Space:").pack(side=tk.LEFT, padx=10); sse = ctk.CTkEntry(bf, width=60); sse.pack(side=tk.LEFT, padx=5); sse.insert(0, "75")
        shf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(shf, text="Miktar (alpha>1):").pack(side=tk.LEFT); ae = ctk.CTkEntry(shf, width=60); ae.pack(side=tk.LEFT, padx=5); ae.insert(0, "1.5"); ctk.CTkLabel(shf, text="Bulanık Kernel (tek):").pack(side=tk.LEFT, padx=10); bke = ctk.CTkEntry(shf, width=60); bke.pack(side=tk.LEFT, padx=5); bke.insert(0, "5")
        all_param_frames = {"GaussianBlur": [kf, gf], "MedianBlur": [kf], "BilateralFilter": [kf, bf], "Netleştirme (Unsharp Mask)": [shf]}
        def update_ui(): [f.pack_forget() for frames in all_param_frames.values() for f in frames]; choice = filter_type.get(); [frame.pack(fill=tk.X, pady=2) for frame in all_param_frames.get(choice, [])]; kf_label.configure(text="Komşuluk Çapı (d):" if choice=="BilateralFilter" else "Kernel Boyutu (tek):"); self.display_image(original_for_preview)
        def apply_preview():
            nonlocal temp_image; current_img = original_for_preview.copy(); choice = filter_type.get(); result_img = current_img
            try:
                k_str = ke.get(); k = int(k_str) if k_str.isdigit() else 1; k = max(1, k)
                if choice != "BilateralFilter": k = k | 1
                if choice == "GaussianBlur": sig = float(se.get()); result_img = cv2.GaussianBlur(current_img, (k, k), sig)
                elif choice == "MedianBlur": result_img = cv2.medianBlur(current_img, k)
                elif choice == "BilateralFilter": d_v = k; sigC = float(sce.get()); sigS = float(sse.get()); result_img = cv2.bilateralFilter(current_img, d_v, sigC, sigS)
                elif choice == "Netleştirme (Unsharp Mask)": alpha_v=float(ae.get()); alpha_v=max(1.0, alpha_v); beta_v=1.0-alpha_v; gamma_v=0; k_blur_str=bke.get(); k_blur=int(k_blur_str) if k_blur_str.isdigit() else 1; k_blur=max(1,k_blur | 1); blurred=cv2.GaussianBlur(current_img,(k_blur,k_blur),0); result_img=cv2.addWeighted(current_img, alpha_v, blurred, beta_v, gamma_v)
                temp_image = result_img; self.display_image(temp_image)
            except ValueError: messagebox.showerror("Hata", "Geçerli sayısal değer girin."); self.display_image(original_for_preview)
            except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Filtreleme hatası: {e}"); self.display_image(original_for_preview)
        def apply_and_close(): apply_preview(); self.image_display = temp_image; self.properties_window.destroy(); self.properties_window = None
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel, apply_preview); update_ui()
    def apply_edge_detection(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        res = self._create_properties_window("Kenar Bulma")
        if res[0] is None: return
        original_for_preview_color, options_frame, params_container_frame, button_frame = res
        if len(self.image_display.shape) == 3: original_for_preview = cv2.cvtColor(self.image_display, cv2.COLOR_BGR2GRAY)
        else: original_for_preview = self.image_display.copy()
        temp_image = original_for_preview.copy()
        algo_type = tk.StringVar(value="Canny"); ctk.CTkLabel(options_frame, text="Algoritma:").pack(side=tk.LEFT, padx=5); algo_choices = ["Canny", "Sobel", "Laplacian", "Scharr"]; ctk.CTkOptionMenu(options_frame, variable=algo_type, values=algo_choices, command=lambda _: update_ui()).pack(side=tk.LEFT, padx=5)
        cf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(cf, text="Eşik 1:").grid(row=0, column=0, sticky="w", padx=5, pady=2); t1e = ctk.CTkEntry(cf, width=80); t1e.grid(row=0, column=1, padx=5, pady=2); t1e.insert(0, "100"); ctk.CTkLabel(cf, text="Eşik 2:").grid(row=1, column=0, sticky="w", padx=5, pady=2); t2e = ctk.CTkEntry(cf, width=80); t2e.grid(row=1, column=1, padx=5, pady=2); t2e.insert(0, "200")
        cef = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(cef, text="Kernel (tek):").grid(row=0, column=0, sticky="w", padx=5, pady=2); kee = ctk.CTkEntry(cef, width=80); kee.grid(row=0, column=1, padx=5, pady=2); kee.insert(0, "3")
        all_edge_frames = {"Canny": [cf], "Sobel": [cef], "Laplacian": [cef], "Scharr": [cef]}
        def update_ui(): [f.pack_forget() for frames in all_edge_frames.values() for f in frames]; choice=algo_type.get(); ( [f.pack(fill=tk.X, pady=2) for f in all_edge_frames.get(choice,[])] ); kee.configure(state=tk.DISABLED if choice=="Scharr" else tk.NORMAL); apply_preview()
        def apply_preview():
            nonlocal temp_image; current_gray = original_for_preview.copy(); choice=algo_type.get(); result_img = current_gray
            try:
                if choice=="Canny": t1=int(t1e.get()); t2=int(t2e.get()); result_img=cv2.Canny(current_gray,t1,t2)
                else: k_str=kee.get(); k=int(k_str) if k_str.isdigit() else 1; k=max(1, k); k=k|1 if choice!="Scharr" else -1; ddepth=cv2.CV_64F
                if choice=="Sobel": sx=cv2.Sobel(current_gray,ddepth,1,0,ksize=k); sy=cv2.Sobel(current_gray,ddepth,0,1,ksize=k); asx=cv2.convertScaleAbs(sx); asy=cv2.convertScaleAbs(sy); result_img=cv2.addWeighted(asx,0.5,asy,0.5,0)
                elif choice=="Laplacian": lap=cv2.Laplacian(current_gray,ddepth,ksize=k); result_img=cv2.convertScaleAbs(lap)
                elif choice=="Scharr": sx=cv2.Scharr(current_gray,ddepth,1,0); sy=cv2.Scharr(current_gray,ddepth,0,1); asx=cv2.convertScaleAbs(sx); asy=cv2.convertScaleAbs(sy); result_img=cv2.addWeighted(asx,0.5,asy,0.5,0)
                temp_image = result_img; self.display_image(temp_image)
            except ValueError: messagebox.showerror("Hata", "Geçerli tam sayı girin."); self.display_image(original_for_preview)
            except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Kenar bulma hatası: {e}"); self.display_image(original_for_preview)
        def apply_and_close(): apply_preview(); self.image_display = temp_image; self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel); update_ui()
    def apply_morphology(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        res = self._create_properties_window("Alan Bulma ve Morfoloji")
        if res[0] is None: return
        original_for_preview, options_frame, params_container_frame, button_frame = res
        if len(original_for_preview.shape) == 3: gray = cv2.cvtColor(original_for_preview, cv2.COLOR_BGR2GRAY)
        else: gray = original_for_preview.copy()
        ret, original_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU); temp_image = original_binary.copy()
        operation_type = tk.StringVar(value="Renklendir"); ctk.CTkLabel(options_frame, text="İşlem Tipi:").pack(side=tk.LEFT, padx=5); op_choices = ["Renklendir", "Aşındırma (Erode)", "Genişletme (Dilate)"]; ctk.CTkOptionMenu(options_frame, variable=operation_type, values=op_choices, command=lambda _: update_ui()).pack(side=tk.LEFT, padx=5)
        mf = ctk.CTkFrame(params_container_frame, fg_color="transparent"); ctk.CTkLabel(mf, text="Kernel Şekli:").grid(row=0, column=0, sticky="w", padx=5, pady=2); ksv = tk.StringVar(value="Dikdörtgen"); ctk.CTkOptionMenu(mf, variable=ksv, values=["Dikdörtgen", "Elips", "Artı"]).grid(row=0, column=1, padx=5, pady=2); ctk.CTkLabel(mf, text="Kernel Boyutu:").grid(row=1, column=0, sticky="w", padx=5, pady=2); ksm = ctk.CTkEntry(mf, width=60); ksm.grid(row=1, column=1, padx=5, pady=2); ksm.insert(0, "3"); ctk.CTkLabel(mf, text="İterasyon:").grid(row=2, column=0, sticky="w", padx=5, pady=2); ite = ctk.CTkEntry(mf, width=60); ite.grid(row=2, column=1, padx=5, pady=2); ite.insert(0, "1")
        def get_morph_kernel():
            shape_map = {"Dikdörtgen": cv2.MORPH_RECT, "Elips": cv2.MORPH_ELLIPSE, "Artı": cv2.MORPH_CROSS}; shape = shape_map.get(ksv.get(), cv2.MORPH_RECT)
            try: k_str = ksm.get(); k = int(k_str) if k_str.isdigit() else 1; k = max(1, k)
            except ValueError: k = 3
            return cv2.getStructuringElement(shape, (k, k))
        def update_ui(): mf.pack_forget(); choice = operation_type.get(); (mf.pack(fill=tk.X, pady=2) if choice != "Renklendir" else None); apply_preview()
        def apply_preview():
            nonlocal temp_image; current_binary = original_binary.copy(); choice=operation_type.get(); result_img = current_binary
            try:
                if choice=="Renklendir": num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(current_binary, 4, cv2.CV_32S); result_img = np.zeros((current_binary.shape[0], current_binary.shape[1], 3), dtype=np.uint8); [ result_img.__setitem__(labels == i, (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))) for i in range(1, num_labels)]
                elif choice in ["Aşındırma (Erode)", "Genişletme (Dilate)"]:
                    ker=get_morph_kernel(); its_str = ite.get(); its=int(its_str) if its_str.isdigit() else 1; its=max(1, its)
                    if choice=="Aşındırma (Erode)": result_img = cv2.erode(current_binary, ker, iterations=its)
                    else: result_img = cv2.dilate(current_binary, ker, iterations=its)
                temp_image = result_img; self.display_image(temp_image)
            except ValueError: messagebox.showerror("Hata", "Geçerli tam sayı girin."); self.display_image(original_binary)
            except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"İşlem hatası: {e}"); self.display_image(original_binary)
        def apply_and_close(): apply_preview(); self.image_display = temp_image; self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window = None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel); update_ui()
    def load_second_image(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce ana resmi açın."); return None
        file_path = filedialog.askopenfilename(title="İkinci Resmi Seç", filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("Tüm Dosyalar", "*.*")]);
        if not file_path: return None
        print(f"--- İkinci resmi açma denemesi: {file_path}")
        try:
            pil_img2 = Image.open(file_path); pil_img2.verify(); pil_img2 = Image.open(file_path); img2_rgb = pil_img2.convert('RGB'); img2 = cv2.cvtColor(np.array(img2_rgb), cv2.COLOR_RGB2BGR); print("İkinci resim Pillow ile açıldı.")
            h1, w1 = self.image_display.shape[:2]; h2, w2 = img2.shape[:2]
            if h1 != h2 or w1 != w2: print(f"İkinci resim boyutlandırılıyor: ({w2},{h2})->({w1},{h1})"); img2 = cv2.resize(img2, (w1, h1), interpolation=cv2.INTER_LINEAR)
            is_main_gray = len(self.image_display.shape) == 2; is_second_color = len(img2.shape) == 3
            if is_main_gray and is_second_color: print("Ana resim gri, ikinci resim griye çevriliyor."); img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
            print("İkinci resim hazırlandı."); return img2
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"İkinci resim hatası: {e}"); return None
    def apply_arithmetic_operations(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        self.second_image = self.load_second_image()
        if self.second_image is None: return
        res = self._create_properties_window("Aritmetik İşlemler")
        if res[0] is None: return
        original_for_preview, options_frame, params_container_frame, button_frame = res
        op_type = tk.StringVar(value="Toplama (Weighted)"); norm_type = tk.StringVar(value="Sınıra Çek (Clip)")
        temp_img = self.image_display.copy()
        ctk.CTkLabel(options_frame, text="İşlem:").pack(side=tk.LEFT, padx=5); op_choices = ["Toplama (Weighted)", "Çıkarma"]; ctk.CTkOptionMenu(options_frame, variable=op_type, values=op_choices, command=lambda _: update_ui()).pack(side=tk.LEFT, padx=5); ctk.CTkLabel(options_frame, text="Sonuç:").pack(side=tk.LEFT, padx=10); norm_choices = ["Sınıra Çek (Clip)", "Normalizasyon (0-255)"]; ctk.CTkOptionMenu(options_frame, variable=norm_type, values=norm_choices).pack(side=tk.LEFT, padx=5)
        add_frame = ctk.CTkFrame(params_container_frame, fg_color="transparent")
        ctk.CTkLabel(add_frame, text="Resim 1 W (α):").grid(row=0, column=0, sticky="w", pady=2); alpha_scale = ctk.CTkSlider(add_frame, from_=0.0, to=1.0, number_of_steps=20); alpha_scale.set(0.5); alpha_scale.grid(row=0, column=1, padx=5, pady=2, sticky="ew")
        ctk.CTkLabel(add_frame, text="Resim 2 W (β):").grid(row=1, column=0, sticky="w", pady=2); beta_label = ctk.CTkLabel(add_frame, text="0.50"); beta_label.grid(row=1, column=1, padx=5, pady=2, sticky="w")
        def update_beta(*args): 
            try: beta_label.configure(text=f"{1.0-alpha_scale.get():.2f}") 
            except: pass
        alpha_scale.configure(command=update_beta)
        ctk.CTkLabel(add_frame, text="Sabit (γ):").grid(row=2, column=0, sticky="w", pady=2); gamma_entry = ctk.CTkEntry(add_frame, width=80); gamma_entry.grid(row=2, column=1, padx=5, pady=2); gamma_entry.insert(0, "0")
        add_frame.columnconfigure(1, weight=1)
        def update_ui(): add_frame.pack_forget(); (add_frame.pack(fill=tk.X, pady=2) if op_type.get()=="Toplama (Weighted)" else None); apply_preview()
        def apply_preview():
            nonlocal temp_img; img1=original_for_preview.copy()
            if self.second_image is None: messagebox.showerror("Hata", "İkinci resim geçerli değil."); return
            img2=self.second_image.copy(); choice=op_type.get(); norm=norm_type.get(); result=None
            try:
                assert img1.shape == img2.shape, f"Boyut/Kanal uyumsuz: A={img1.shape}, İ={img2.shape}"
                if choice=="Toplama (Weighted)": a=alpha_scale.get(); b=1.0-a; g=float(gamma_entry.get()); result=cv2.addWeighted(img1,a,img2,b,g)
                elif choice=="Çıkarma": result=cv2.subtract(img1,img2)
                if result is not None: temp_img = cv2.normalize(result,None,0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U) if norm=="Normalizasyon (0-255)" else result; self.display_image(temp_img)
                else: self.display_image(original_for_preview)
            except ValueError: messagebox.showerror("Hata","Sayısal değer girin."); self.display_image(original_for_preview)
            except AssertionError as ae: messagebox.showerror("Uyum Hatası", str(ae)); self.display_image(original_for_preview); self.properties_window.destroy(); self.properties_window=None
            except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata",f"Aritmetik hata: {e}"); self.display_image(original_for_preview)
        def apply_and_close(): apply_preview(); self.image_display=temp_img; self.properties_window.destroy(); self.properties_window=None; self.second_image=None
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window=None; self.second_image=None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel, apply_preview); update_ui()
    def apply_logical_operations(self):
        if self.image_display is None: messagebox.showwarning("Uyarı", "Önce resim açın."); return
        self.second_image = self.load_second_image()
        if self.second_image is None: return
        res = self._create_properties_window("Mantıksal Operatörler")
        if res[0] is None: return
        original_for_preview, options_frame, params_container_frame, button_frame = res
        op_type = tk.StringVar(value="AND"); temp_img = self.image_display.copy()
        ctk.CTkLabel(options_frame, text="Operatör:").pack(side=tk.LEFT, padx=5); op_choices = ["AND", "OR", "XOR", "NOT (Resim 1)", "NAND", "NOR"]; ctk.CTkOptionMenu(options_frame, variable=op_type, values=op_choices, command=lambda _: apply_preview()).pack(side=tk.LEFT, padx=5)
        def apply_preview():
            nonlocal temp_img; img1=original_for_preview.copy()
            if self.second_image is None: messagebox.showerror("Hata", "İkinci resim yüklenememiş."); return
            img2=self.second_image.copy(); choice=op_type.get(); result_img=None
            try:
                assert img1.shape == img2.shape, f"Boyut/Kanal uyumsuz: A={img1.shape}, İ={img2.shape}"
                op_map = {"AND": cv2.bitwise_and(img1, img2), "OR": cv2.bitwise_or(img1, img2), "XOR": cv2.bitwise_xor(img1, img2), "NOT (Resim 1)": cv2.bitwise_not(img1), "NAND": cv2.bitwise_not(cv2.bitwise_and(img1, img2)), "NOR": cv2.bitwise_not(cv2.bitwise_or(img1, img2))}
                if choice in op_map: result_img = op_map[choice]
                temp_img = result_img; self.display_image(temp_img)
            except AssertionError as ae: messagebox.showerror("Uyum Hatası", str(ae)); self.display_image(original_for_preview); self.properties_window.destroy(); self.properties_window=None
            except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Mantıksal işlem hatası: {e}"); self.display_image(original_for_preview)
        def apply_and_close(): apply_preview(); self.image_display=temp_img; self.properties_window.destroy(); self.properties_window=None; self.second_image=None
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window=None; self.second_image=None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel); apply_preview()
    def apply_background_subtraction(self):
        messagebox.showinfo("Adım 1/3", "Lütfen sadece arka planın olduğu resmi seçin."); bg_img = self.load_second_image_for_bgsub("Arka Plan Resmini Seç");
        if bg_img is None: return
        messagebox.showinfo("Adım 2/3", "Lütfen nesnenin de olduğu (aynı arka planlı) resmi seçin."); fg_img = self.load_second_image_for_bgsub("Nesne İçeren Resmi Seç");
        if fg_img is None: return
        h_bg, w_bg = bg_img.shape[:2]; h_fg, w_fg = fg_img.shape[:2]
        if h_bg != h_fg or w_bg != w_fg: messagebox.showinfo("Bilgi", "Nesne içeren resim boyutlandırılıyor."); fg_img = cv2.resize(fg_img, (w_bg, h_bg), interpolation=cv2.INTER_LINEAR)
        res = self._create_properties_window("Arka Plan Çıkarma Ayarları")
        if res[0] is None: return
        original_for_preview, options_frame, params_frame, button_frame = res
        output_type = tk.StringVar(value="Renkli Nesne"); temp_image = None
        ctk.CTkLabel(params_frame, text="Fark Eşiği:").grid(row=0, column=0, sticky="w", padx=5, pady=2); ts_value_label = ctk.CTkLabel(params_frame, text="30", width=30); ts_value_label.grid(row=0, column=2, padx=(5,10), pady=2)
        ts = ctk.CTkSlider(params_frame, from_=0, to=255, number_of_steps=255, command=lambda v: update_thresh_val(v)); ts.set(30); ts.grid(row=0, column=1, padx=5, pady=2, sticky="ew"); mcv = tk.IntVar(value=1); ctk.CTkCheckBox(params_frame, text="Maskeyi Temizle (Morfoloji)", variable=mcv, onvalue=1, offvalue=0).grid(row=1, column=0, columnspan=3, sticky="w", padx=5, pady=2); ctk.CTkLabel(params_frame, text="Çıktı Türü:").grid(row=2, column=0, sticky="w", pady=(10,2), padx=5)
        radio_frame = ctk.CTkFrame(params_frame, fg_color="transparent"); radio_frame.grid(row=3, column=0, columnspan=3, sticky="w", padx=5)
        ctk.CTkRadioButton(radio_frame, text="Renkli Nesne", variable=output_type, value="Renkli Nesne", command=lambda: apply_preview()).pack(anchor="w", pady=1)
        ctk.CTkRadioButton(radio_frame, text="Gri Nesne", variable=output_type, value="Gri Nesne", command=lambda: apply_preview()).pack(anchor="w", pady=1)
        ctk.CTkRadioButton(radio_frame, text="Maske", variable=output_type, value="Maske", command=lambda: apply_preview()).pack(anchor="w", pady=1)
        params_frame.columnconfigure(1, weight=1)
        def update_thresh_val(value): ts_value_label.configure(text=f"{int(value)}"); apply_preview()
        def apply_preview(event=None):
            nonlocal temp_image
            try:
                diff = cv2.absdiff(bg_img, fg_img); gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY); _, mask = cv2.threshold(gray_diff, int(ts.get()), 255, cv2.THRESH_BINARY)
                if mcv.get(): kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)); mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
                out = output_type.get(); temp_image = mask if out=="Maske" else (cv2.bitwise_and(cv2.cvtColor(fg_img,cv2.COLOR_BGR2GRAY), cv2.cvtColor(fg_img,cv2.COLOR_BGR2GRAY), mask=mask) if out=="Gri Nesne" else cv2.bitwise_and(fg_img, fg_img, mask=mask))
                self.display_image(temp_image)
            except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"Arka plan çıkarma hatası: {e}")
        def apply_and_close():
            apply_preview();
            if temp_image is not None: self.image_display = temp_image; self.display_image(self.image_display)
            self.properties_window.destroy(); self.properties_window=None
        def cancel(): self.display_image(self.image_display); self.properties_window.destroy(); self.properties_window=None
        self._add_apply_cancel_buttons(button_frame, apply_and_close, cancel); apply_preview()

    def load_second_image_for_bgsub(self, title):
        file_path = filedialog.askopenfilename(title=title, filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("Tüm Dosyalar", "*.*")])
        if not file_path: return None
        try: pil_img = Image.open(file_path); pil_img.verify(); pil_img = Image.open(file_path); img_rgb = pil_img.convert('RGB'); img = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR); return img
        except Exception as e: print(traceback.format_exc()); messagebox.showerror("Hata", f"'{title}' yüklenirken hata: {e}"); return None
if __name__ == "__main__":
    missing_libs = []
    try: from PIL import ImageTk
    except ImportError: missing_libs.append("Pillow")
    try: import customtkinter
    except ImportError: missing_libs.append("customtkinter")
    try: import cv2
    except ImportError: missing_libs.append("opencv-python")
    try: import numpy
    except ImportError: missing_libs.append("numpy")
    try: import matplotlib
    except ImportError: missing_libs.append("matplotlib")

    if missing_libs: messagebox.showerror("Eksik Kütüphane(ler)", f"Şu kütüphaneler eksik:\n{', '.join(missing_libs)}\n\nLütfen 'pip install {' '.join(missing_libs)}' komutu ile kurun."); exit()

    app = ImageProcessorApp()
    app.mainloop()