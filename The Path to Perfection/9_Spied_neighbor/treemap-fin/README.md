# treemap-fin

Реализация расширенной модели treemap-визуализации (в духе SequoiaView):
squarified-разбиение с памятью, cushion-затенение, агрегация мелких узлов,
метрики качества и рекомендации для LLM по построению финансовой системы
с положительной обратной связью «деньги → развитие»

## Дополнительно

### Обход реальной ФС
```bash
python examples/demo_fs.py /path/to/dir
```

Создаёт demo_fs.png — визуализацию реального каталога.

Интерактив

```python
from treemap.interactive import ViewState
st = ViewState(root, 800, 600)
st.set_filter(".mp4")
st.render().save("view.png")
st.drill_down(node)
st.zoom_out()
```

GLSL-шейдер

src/treemap/shaders/cushion.glsl — полноценный шейдер с нормалями,
Ламбертом и спекуляром. Пояснения — в docs/SHADER_NOTES.md.

## NTFS/MFT

```bash
python examples/demo_ntfs.py "\\\\.\\C:"
```

Требует прав администратора на Windows. На Linux/macOS можно передать
путь к образу диска (созданному dd). Парсер читает BPB, записи MFT,
атрибуты $FILE_NAME (0x30) и $DATA (0x80), строит дерево по
parent_ref. Не поддерживает сжатые/разреженные файлы и ADS.

Экспорт/импорт JSON

```python
from treemap.io_json import save, load
save(root, "layout.json", 1200, 800)
root2, w, h = load("layout.json")
```

Формат версионирован (version: 1), хранит геометрию каждого узла —
удобно для кэширования раскладки и обмена между инструментами.
