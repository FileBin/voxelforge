/* vf_textwrap.h — перенос строки панели по СЛОВАМ, без зависимостей.
 *
 * Прежний перенос жил внутри draw_dbg_overlay и правил ОДИН статический
 * буфер: после каждой строки восстанавливал затёртый нулём символ, а
 * указатели строк (`row_of`) продолжали смотреть в тот же буфер. К моменту
 * отрисовки все нули были восстановлены — и каждая строка печатала остаток
 * текста целиком: хвост длинной HUD-строки налезал на следующую строку,
 * одна и та же фраза повторялась дважды.
 *
 * Здесь строки НЕ правятся: `vf_wrap_text` только возвращает (начало, длина)
 * куски ИСХОДНОГО текста и флаг «дописать многоточие». Рисующий копирует
 * кусок в свой буфер и, если tail, дописывает "...". Правила:
 *   * напечатанная строка (len + 3 при tail) не длиннее cols — то есть текст
 *     физически не может выйти за прямоугольник панели;
 *   * режем по пробелам (слово не рвём);
 *   * слово длиннее строки — обрезаем и ставим "...";
 *   * не влезло в max_rows — последняя строка помечается "...".
 *
 * Тест — c/vf_textwrap_test.c (scripts/ui-layout-test.sh), без Vulkan.
 */
#ifndef VF_TEXTWRAP_H
#define VF_TEXTWRAP_H

typedef struct {
    const char *p;  /* начало куска в исходной строке */
    int len;        /* сколько знаков ИСХОДНИКА печатать */
    int tail;       /* 1 — после куска дописать "..." (3 знака, входят в cols) */
} vf_wrap_row;

/* Разложить text на строки не длиннее cols. Возвращает число строк
 * (0 для пустой строки). rows заполняется, если не NULL; max_rows — ёмкость.
 * Хвост, не влезший в max_rows, помечается многоточием у последней строки. */
static inline int vf_wrap_text(const char *text, int cols, int max_rows, vf_wrap_row *rows) {
    if (!text || !rows || max_rows <= 0) return 0;
    if (cols < 6) cols = 6;
    int n = 0;
    const char *s = text;
    while (*s && n < max_rows) {
        int remain = 0;
        while (s[remain]) remain++;
        int take, tail = 0;
        if (remain <= cols) {
            take = remain;
        } else {
            /* Последний пробел, при котором строка ещё влезает целиком. */
            int sp = -1;
            for (int i = 0; i < cols; i++) {
                if (s[i] == ' ') sp = i;
            }
            if (sp > 0) {
                take = sp;                 /* по слову; остаток — следующая строка */
            } else {
                take = cols - 3;           /* слово длиннее строки: обрезка + "..." */
                tail = 1;
            }
        }
        if (take < 1) take = 1;
        rows[n].p = s;
        rows[n].len = take;
        rows[n].tail = tail;
        n++;
        if (tail) break;                   /* после обрезки слова текст не продолжается */
        s += take;
        while (*s == ' ') s++;
        if (!*s) break;
        if (n == max_rows) {
            /* Есть ещё текст, а строк больше нет: последнюю помечаем. */
            vf_wrap_row *last = &rows[n - 1];
            if (last->len + 3 > cols) last->len = cols - 3;
            last->tail = 1;
            break;
        }
    }
    return n;
}

/* ── Геометрия панели ────────────────────────────────────────────────────
 * Прямоугольник панели считается ТОЛЬКО из размера окна и констант
 * (число колонок и строк, шаг знака/строки). Ни текст, ни его длина в этом
 * не участвуют — иначе числа (такт, мс) меняли бы ширину, и край фона
 * «плыл» бы по первым знакам заголовка. */
typedef struct {
    float x0, y0, w, h;
    int cols;
} vf_panel_geom;

static inline vf_panel_geom vf_panel_geom_make(float W, float H, float ch, float lh,
                                               int cols, int rows) {
    vf_panel_geom g;
    float w = 24.0f + (float)cols * ch;
    float maxw = W - 20.0f;
    if (w > maxw) w = maxw;
    if (w < 24.0f + 4.0f * ch) w = 24.0f + 4.0f * ch;
    int c = (int)((w - 24.0f) / ch);
    if (c > cols) c = cols;
    if (c < 4) c = 4;
    g.x0 = 10.0f;
    g.w = w;
    g.h = 2.0f * lh + lh * (float)rows + 6.0f;
    g.y0 = H - g.h - 10.0f;
    if (g.y0 < 10.0f) g.y0 = 10.0f;
    g.cols = c;
    return g;
}

#endif /* VF_TEXTWRAP_H */
