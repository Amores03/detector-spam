import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.html_utils import strip_tags

# 3️⃣ Probar strip_tags directamente
html = '<tr><td align="left"><a href="../../issues/51/16.html#article">Phrack World News</a></td>'
print('\n', html, '\n')
print("HTML limpio:", strip_tags(html))
