package stsrecorder;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.megacrit.cardcrawl.actions.AbstractGameAction;
import com.megacrit.cardcrawl.actions.GameActionManager;
import com.megacrit.cardcrawl.core.AbstractCreature;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.lang.reflect.Field;
import java.util.HashMap;
import java.util.Map;

/**
 * Optional action-queue trace. Enabled only when STS_TRACE is set (a file path); it changes nothing in the game.
 *
 * Every effect in the real game is an AbstractGameAction pushed onto GameActionManager.actions. The push order plus
 * the queue discipline (bottom = FIFO, top = LIFO) is the resolution order; animations (effectList) never reorder it.
 * One line per push: seq, where, class, target, amount, and the damage/power detail when available.
 */
public class Trace {
    private static final String PATH = System.getenv("STS_TRACE");
    private static BufferedWriter out;
    private static long seq = 0;
    private static boolean failed = false;
    private static final Map<String, Field> FIELDS = new HashMap<String, Field>();

    private static Field find(Class<?> c, String name) {
        for (Class<?> k = c; k != null; k = k.getSuperclass()) {
            try {
                Field f = k.getDeclaredField(name);
                f.setAccessible(true);
                return f;
            } catch (NoSuchFieldException ignored) {
                // keep walking up
            } catch (Throwable t) {
                return null;
            }
        }
        return null;
    }

    private static Field field(Class<?> c, String name) {
        String key = c.getName() + "#" + name;
        if (FIELDS.containsKey(key)) return FIELDS.get(key);
        Field f = find(c, name);
        FIELDS.put(key, f);
        return f;
    }

    private static Object get(Object o, String name) {
        if (o == null) return null;
        Field f = field(o.getClass(), name);
        if (f == null) return null;
        try { return f.get(o); } catch (Throwable t) { return null; }
    }

    private static void write(String where, AbstractGameAction a) {
        if (PATH == null || failed) return;
        try {
            if (out == null) out = new BufferedWriter(new FileWriter(PATH, false), 1 << 16);
            StringBuilder sb = new StringBuilder(128);
            sb.append(++seq).append('\t').append(where).append('\t')
              .append(a.getClass().getSimpleName()).append('\t')
              .append(name(a.target)).append('\t').append(a.amount);
            Object power = get(a, "powerToApply");
            if (power != null) {
                sb.append("\tpower=").append(get(power, "ID"));
            }
            Object info = get(a, "info");
            if (info != null) {
                sb.append("\tbase=").append(get(info, "base"));
                sb.append("\tout=").append(get(info, "output"));
                sb.append("\ttype=").append(get(info, "type"));
            }
            sb.append('\n');
            out.write(sb.toString());
            out.flush();
        } catch (Throwable t) {
            failed = true;
        }
    }

    private static String name(AbstractCreature c) {
        if (c == null) return "-";
        try {
            return c.id == null ? c.name : c.id;
        } catch (Throwable t) {
            return "?";
        }
    }

    @SpirePatch(clz = GameActionManager.class, method = "addToBottom")
    public static class Bottom {
        @SpirePostfixPatch
        public static void Postfix(GameActionManager __instance, AbstractGameAction action) {
            write("B", action);
        }
    }

    @SpirePatch(clz = GameActionManager.class, method = "addToTop")
    public static class Top {
        @SpirePostfixPatch
        public static void Postfix(GameActionManager __instance, AbstractGameAction action) {
            write("T", action);
        }
    }

    @SpirePatch(clz = GameActionManager.class, method = "addToTurnStart")
    public static class TurnStart {
        @SpirePostfixPatch
        public static void Postfix(GameActionManager __instance, AbstractGameAction action) {
            write("S", action);
        }
    }

    @SpirePatch(clz = GameActionManager.class, method = "addToNextCombat")
    public static class NextCombat {
        @SpirePostfixPatch
        public static void Postfix(GameActionManager __instance, AbstractGameAction action) {
            write("N", action);
        }
    }
}
