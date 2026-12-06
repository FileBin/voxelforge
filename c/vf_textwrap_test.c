/* Тест переноса строк панели: каждая строка влезает в ширину, слова не
 * рвутся, хвост не дублируется.
 *
 *   scripts/ui-layout-test.sh   (cc + запуск, без Vulkan и окна)
 */
#include "vf_textwrap.h"
#include <stdio.h>
#include <string.h>

#define MAXR 10
static int failures = 0;

static void check(int cond, const char *what) {
    if (!cond) { printf("FAIL: %s\n", what); failures++; }
}

/* printed = len + 3 при tail; обязано быть <= cols. */
static int printed(const vf_wrap_row *r) { return r->len + (r->tail ? 3 : 0); }

static void wrap_case(const char *text, int cols, int max_rows, int want_rows) {
    vf_wrap_row rows[MAXR];
    int n = vf_wrap_text(text, cols, max_rows, rows);
    check(n == want_rows, "число строк");
    check(n <= max_rows, "строк больше max_rows");
    for (int i = 0; i < n; i++) {
        check(rows[i].len > 0, "пустая строка");
        check(printed(&rows[i]) <= cols, "напечатанная строка шире cols");
        check(rows[i].tail == 0 || i == n - 1, "многоточие не в последней строке");
        /* Кусок — подстрока исходника в правильном порядке. */
        check(rows[i].p >= text && rows[i].p + rows[i].len <= text + strlen(text),
              "кусок вне исходника");
    }
}

int main(void) {
    /* Длинная HUD-строка владельца: печатается в 3 строки по 64 колонки. */
    const char *hud =
        "set 0/4 (all) | ring -0 | [dbg] tick 95 | poses 2 pairs 1 (drop 0) | "
        "contacts 1 (depth 0.0 mm) | impulses 0 | CCD 0 | sleep 0 | 0.7 ms alpha 0.90";
    {
        vf_wrap_row rows[MAXR];
        int n = vf_wrap_text(hud, 64, 6, rows);
        check(n >= 2 && n <= 3, "HUD в 2-3 строки по 64");
        for (int i = 0; i < n; i++) check(printed(&rows[i]) <= 64, "HUD: строка <= 64");
    }
    /* Детерминированный перенос по словам: 10 слов по 2 знака, cols 10 —
     * в строку влезает ровно 3 слова ("w1 w2 w3" = 8 знаков), дальше 11. */
    wrap_case("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10", 10, 10, 4);
    /* Короткая — одна строка, без многоточия. */
    wrap_case("PHYSICS DEBUG (F7)", 64, 6, 1);
    /* Пустая — ноль строк. */
    wrap_case("", 64, 6, 0);
    /* Слово длиннее строки: обрезка до cols-3 + "...", без рванья на строки. */
    {
        const char *one = "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz";
        vf_wrap_row rows[MAXR];
        int n = vf_wrap_text(one, 16, 6, rows);
        check(n == 1, "длинное слово = одна строка");
        check(rows[0].len == 13 && rows[0].tail == 1, "длинное слово: 13 знаков + '...'");
        check(printed(&rows[0]) == 16, "обрезка ровно по cols");
    }
    /* Больше max_rows: последняя строка помечена "...", и она влезает. */
    {
        vf_wrap_row rows[2];
        int n = vf_wrap_text(hud, 20, 2, rows);
        check(n == 2, "max_rows соблюдён");
        check(rows[1].tail == 1, "обрезанный хвост помечен многоточием");
        check(printed(&rows[1]) <= 20, "помеченная строка влезает");
    }
    /* Сумма знаков исходника по строкам ≤ длины исходника (ничего не
     * дублируется: старый дефект печатал остаток дважды). */
    {
        vf_wrap_row rows[MAXR];
        int n = vf_wrap_text(hud, 56, 6, rows);
        int sum = 0;
        for (int i = 0; i < n; i++) sum += rows[i].len;
        check(sum <= (int)strlen(hud), "строки не длиннее исходника");
    }
    /* ГЕОМЕТРИЯ НЕ ЗАВИСИТ ОТ ТЕКСТА: два кадра с разными числами дают один
     * и тот же прямоугольник, а любой текст влезает в его ширину. */
    {
        const char *a = "set 0/4 (all) | [dbg] tick 9 | contacts 1 (depth 0.0 mm)";
        const char *b = "set 0/4 (all) | [dbg] tick 1234 | contacts 12 (depth 0.123 mm)";
        vf_panel_geom ga = vf_panel_geom_make(1280, 720, 12.0f, 18.0f, 64, 6);
        vf_panel_geom gb = vf_panel_geom_make(1280, 720, 12.0f, 18.0f, 64, 6);
        check(ga.x0 == gb.x0 && ga.y0 == gb.y0 && ga.w == gb.w && ga.h == gb.h,
              "rect одинаков для разных чисел");
        vf_wrap_row ra[MAXR], rb[MAXR];
        int na = vf_wrap_text(a, ga.cols, 6, ra);
        int nb = vf_wrap_text(b, gb.cols, 6, rb);
        int ma = 0, mb = 0;
        for (int i = 0; i < na; i++) if (printed(&ra[i]) > ma) ma = printed(&ra[i]);
        for (int i = 0; i < nb; i++) if (printed(&rb[i]) > mb) mb = printed(&rb[i]);
        check(ma <= ga.cols && mb <= gb.cols, "строки обоих кадров влезают в cols");
        check(12.0f + (float)ma * 12.0f <= ga.w, "текст кадра A внутри фона");
        check(12.0f + (float)mb * 12.0f <= gb.w, "текст кадра B внутри фона");
        /* Крошечное окно: панель не выходит за края. */
        vf_panel_geom g = vf_panel_geom_make(200, 160, 12.0f, 18.0f, 64, 6);
        check(g.w <= 200 - 20 + 0.01f, "узкое окно: ширина в пределах");
        check(g.y0 >= 10.0f && g.y0 + g.h <= 160.0f, "низкое окно: высота в пределах");
    }
    printf("[textwrap] %s (%d провалов)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
