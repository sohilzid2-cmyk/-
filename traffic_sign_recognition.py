"""Educational traffic-sign image recognizer based on OpenCV color and shape heuristics."""
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np


def recognize_traffic_sign(image_bgr):
    """Classify the clearest red, blue, or yellow sign-like contour in an image."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("الصورة فارغة أو لم تُقرأ بشكل صحيح.")
    height, width = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    red_low = cv2.inRange(hsv, np.array([0, 70, 45]), np.array([12, 255, 255]))
    red_high = cv2.inRange(hsv, np.array([168, 70, 45]), np.array([180, 255, 255]))
    masks = {
        "أحمر": cv2.bitwise_or(red_low, red_high),
        "أزرق": cv2.inRange(hsv, np.array([90, 65, 45]), np.array([135, 255, 255])),
        "أصفر": cv2.inRange(hsv, np.array([15, 70, 70]), np.array([38, 255, 255])),
    }
    kernel = np.ones((5, 5), np.uint8)
    candidates = []
    minimum_area = max(120, height * width * 0.003)
    for color, mask in masks.items():
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < minimum_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approx = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
            vertices = len(approx)
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            candidates.append((area, color, contour, vertices, circularity))
    if not candidates:
        return "لم تُكتشف إشارة واضحة", "جرّب صورة أوضح تُظهر الإشارة كاملة وبألوانها الأصلية.", image_bgr.copy()

    area, color, contour, vertices, circularity = max(candidates, key=lambda item: item[0])
    if color == "أصفر" and 3 <= vertices <= 5:
        label = "إشارة تحذير مثلثة"
        explanation = "تم رصد لون أصفر وشكل قريب من المثلث؛ غالباً تشير إشاراته إلى تحذير."
    elif color == "أزرق" and circularity >= 0.55 and vertices >= 5:
        label = "إشارة إلزام دائرية"
        explanation = "تم رصد اللون الأزرق وشكل دائري؛ تصنّفها القواعد كإشارة إلزام."
    elif color == "أحمر" and circularity >= 0.52 and vertices >= 5:
        label = "إشارة منع/تنظيم دائرية"
        explanation = "تم رصد اللون الأحمر وشكل دائري؛ تصنّفها القواعد كإشارة منع أو تنظيم."
    elif color == "أحمر" and 3 <= vertices <= 5:
        label = "إشارة تحذير ذات إطار أحمر"
        explanation = "تم رصد إطار أحمر وشكل متعدد الأضلاع؛ قد تكون إشارة تحذير مثلثة."
    elif color == "أحمر" and vertices >= 6:
        label = "إشارة توقف أو منع متعددة الأضلاع"
        explanation = "تم رصد مساحة حمراء وشكل متعدد الأضلاع؛ راجع الصورة للتأكد من نوع الإشارة."
    else:
        label = f"شكل ملوّن ({color}) غير محدد"
        explanation = "اكتشف البرنامج لوناً واضحاً، لكن الشكل لا يطابق القواعد التعليمية المعروفة."

    annotated = image_bgr.copy()
    x, y, box_w, box_h = cv2.boundingRect(contour)
    cv2.rectangle(annotated, (x, y), (x + box_w, y + box_h), (0, 220, 0), 3)
    return label, f"{explanation}\nعدد الزوايا التقريبي: {vertices} | اللون الغالب: {color}", annotated


class TrafficSignApp:
    def __init__(self, root):
        self.root = root
        root.title("نظام التعرّف على إشارات المرور")
        root.geometry("820x640")
        root.minsize(650, 500)
        root.configure(bg="#f3f6fb")
        self.image_bgr = None
        self.display_bgr = None
        self.photo = None

        tk.Label(root, text="نظام التعرّف على إشارات المرور", font=("Arial", 21, "bold"),
                 bg="#f3f6fb", fg="#183153").pack(pady=(16, 4))
        tk.Label(root, text="حمّل صورة لإشارة واضحة ثم اطلب تحليل اللون والشكل", font=("Arial", 11),
                 bg="#f3f6fb", fg="#53657d").pack(pady=(0, 10))
        buttons = tk.Frame(root, bg="#f3f6fb")
        buttons.pack(pady=4)
        tk.Button(buttons, text="اختيار صورة", command=self.open_image, font=("Arial", 11, "bold"),
                  bg="#2563eb", fg="white", relief="flat", padx=15, pady=8).pack(side="left", padx=5)
        tk.Button(buttons, text="تعرّف على الإشارة", command=self.analyze, font=("Arial", 11, "bold"),
                  bg="#15803d", fg="white", relief="flat", padx=15, pady=8).pack(side="left", padx=5)

        self.preview = tk.Label(root, text="لم تُفتح صورة بعد", bg="white", fg="#64748b",
                                font=("Arial", 14), relief="solid", bd=1)
        self.preview.pack(fill="both", expand=True, padx=28, pady=10)
        self.result = tk.Label(root, text="", font=("Arial", 15, "bold"), bg="#f3f6fb", fg="#183153")
        self.result.pack(pady=(2, 2))
        self.details = tk.Label(root, text="", font=("Arial", 10), bg="#f3f6fb", fg="#53657d", wraplength=760)
        self.details.pack(pady=(0, 5))
        tk.Label(root, text="نموذج تعليمي يعتمد قواعد لون وشكل؛ لا يستخدم للتوجيه أو القيادة الفعلية.",
                 font=("Arial", 9), bg="#f3f6fb", fg="#9b1c1c").pack(pady=(0, 10))
        self.preview.bind("<Configure>", self.refresh_preview)

    def open_image(self):
        path = filedialog.askopenfilename(title="اختر صورة إشارة مرور",
                                          filetypes=[("صور", "*.png *.jpg *.jpeg *.bmp *.webp")])
        if not path:
            return
        try:
            raw = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("صيغة الصورة غير مدعومة.")
            self.image_bgr = image
            self.display_bgr = image
            self.result.configure(text="الصورة جاهزة للتحليل", fg="#183153")
            self.details.configure(text="")
            self.show_preview()
        except Exception as error:
            messagebox.showerror("تعذر فتح الصورة", str(error))

    def analyze(self):
        if self.image_bgr is None:
            messagebox.showinfo("تنبيه", "اختر صورة أولاً.")
            return
        try:
            label, explanation, annotated = recognize_traffic_sign(self.image_bgr)
            self.display_bgr = annotated
            self.result.configure(text=f"التصنيف: {label}", fg="#15803d" if "لم تُكتشف" not in label else "#b45309")
            self.details.configure(text=explanation)
            self.show_preview()
        except Exception as error:
            messagebox.showerror("تعذر التحليل", str(error))

    def show_preview(self):
        if self.display_bgr is None:
            return
        rgb = cv2.cvtColor(self.display_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        max_width = max(self.preview.winfo_width() - 16, 320)
        max_height = max(self.preview.winfo_height() - 16, 220)
        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.photo, text="")

    def refresh_preview(self, _event=None):
        if self.display_bgr is not None:
            self.root.after_idle(self.show_preview)


if __name__ == "__main__":
    main = tk.Tk()
    TrafficSignApp(main)
    main.mainloop()
