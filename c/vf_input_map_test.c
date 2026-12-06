/* Тест пересчёта мыши из точек окна в пиксели образа (c/vf_input_map.h).
 *
 *   scripts/view-input-test.sh
 *
 * Проверяется ровно то, из-за чего луч выбора уходил мимо тела на HiDPI: при
 * масштабе != 1 точка окна и пиксель образа — РАЗНЫЕ координаты.
 */
#include <math.h>
#include <stdio.h>

#include "vf_input_map.h"

static int fails = 0;

static void near(const char *what, float got, float want) {
    if (fabsf(got - want) > 1e-3f) {
        fprintf(stderr, "ПРОВАЛ %s: получили %.4f, ждали %.4f\n", what, (double)got, (double)want);
        fails++;
    }
}

int main(void) {
    /* 1) Масштаб 1:1 — точка остаётся точкой, коэффициент 1. */
    {
        float x = 640.0f, y = 400.0f;
        float s = vf_mouse_to_image(&x, &y, 1280, 800, 1280, 800);
        near("1:1 scale", s, 1.0f);
        near("1:1 x", x, 640.0f);
        near("1:1 y", y, 400.0f);
    }
    /* 2) HiDPI 2x (1280x720 точек -> 2560x1440 пикселей): центр окна обязан
     * стать центром образа. До правки mx/my оставались 640x360, а луч строился
     * по образу 2560x1440 — попадание уезжало в угол. */
    {
        float x = 640.0f, y = 360.0f;
        float s = vf_mouse_to_image(&x, &y, 1280, 720, 2560, 1440);
        near("2x scale", s, 2.0f);
        near("2x x", x, 1280.0f);
        near("2x y", y, 720.0f);
    }
    /* 3) Фракционный масштаб 1.25 (частый KDE/Wayland): 1280x720 -> 1600x900. */
    {
        float x = 640.0f, y = 360.0f;
        float s = vf_mouse_to_image(&x, &y, 1280, 720, 1600, 900);
        near("1.25x scale", s, 1.25f);
        near("1.25x x", x, 800.0f);
        near("1.25x y", y, 450.0f);
    }
    /* 4) Оси считаются РАЗДЕЛЬНО: драйвер зажал размер по X (окно 1280x720,
     * образ 1280x1080 — так бывает при масштабировании одной оси). X обязан
     * остаться 640, Y — уехать на 1.5. */
    {
        float x = 640.0f, y = 360.0f;
        vf_mouse_to_image(&x, &y, 1280, 720, 1280, 1080);
        near("раздельные оси x", x, 640.0f);
        near("раздельные оси y", y, 540.0f);
    }
    /* 5) Вырожденный размер (окно свёрнуто, 0x0): координату НЕ портим —
     * последняя позиция мыши нужна, когда окно вернётся. */
    {
        float x = 123.0f, y = 45.0f;
        float s = vf_mouse_to_image(&x, &y, 0, 0, 1280, 800);
        near("0x0 scale", s, 1.0f);
        near("0x0 x", x, 123.0f);
        near("0x0 y", y, 45.0f);
    }
    if (fails == 0) {
        printf("view-input: 5 проверок пройдено (1:1, 2x, 1.25x, раздельные оси, 0x0)\n");
        return 0;
    }
    fprintf(stderr, "view-input: %d провалов\n", fails);
    return 1;
}
