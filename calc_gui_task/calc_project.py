import tkinter as tk
from tkinter import messagebox

# إنشاء نافذة رئيسية
root = tk.Tk()
root.title("آلة حاسبة متكاملة")
root.geometry("400x600")  # حجم النافذة

# المتغير اللي هيعرض النتائج
entry_text = tk.StringVar()

# إنشاء صندوق النص
entry = tk.Entry(root, textvariable=entry_text, font=('Arial', 24), bd=5, relief='ridge', justify='right')
entry.pack(fill='both', ipadx=8, pady=10, padx=10)

# دالة لإضافة الرقم أو العملية إلى الصندوق
def click(button_text):
    entry_text.set(entry_text.get() + str(button_text))

# دالة لتنفيذ العملية الحسابية
def calculate():
    try:
        result = eval(entry_text.get())  # تنفيذ العملية
        entry_text.set(result)
    except Exception as e:
        messagebox.showerror("خطأ", "عملية غير صحيحة")

# دالة لمسح الصندوق
def clear():
    entry_text.set("")

# قائمة الأزرار
buttons = [
    ['7', '8', '9', '/'],
    ['4', '5', '6', '*'],
    ['1', '2', '3', '-'],
    ['0', '.', '=', '+'],
    ['C']
]

# إنشاء أزرار في واجهة المستخدم
for row in buttons:
    frame = tk.Frame(root)
    frame.pack(expand=True, fill='both')
    for button in row:
        if button == '=':
            b = tk.Button(frame, text=button, font=('Arial', 20), fg='white', bg='green', command=calculate)
        elif button == 'C':
            b = tk.Button(frame, text=button, font=('Arial', 20), fg='white', bg='red', command=clear)
        else:
            b = tk.Button(frame, text=button, font=('Arial', 20), command=lambda x=button: click(x))
        b.pack(side='left', expand=True, fill='both')

# تشغيل التطبيق
root.mainloop()
