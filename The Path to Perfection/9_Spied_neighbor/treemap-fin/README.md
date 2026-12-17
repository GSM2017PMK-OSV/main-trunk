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

Тесты

```bash
pytest -q
