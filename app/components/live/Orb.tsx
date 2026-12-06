// Live's orb: it swells with the voice it hears while listening, breathes
// while a reply is spoken, drifts while it thinks, and goes dim when muted.

import { useEffect, useState } from "react";
import { Animated, Easing, Platform, StyleSheet, View } from "react-native";

import { Icon, type IconName } from "@/components/Icon";
import type { LivePhase } from "@/lib/voice/useLive";
import { useTheme } from "@/lib/theme";
import { orbLevel } from "@/lib/voice/vad";

const SIZE = 168;
const native = Platform.OS !== "web";

export function Orb({ phase, level }: { phase: LivePhase; level: number }) {
  const c = useTheme();
  const [swell] = useState(() => new Animated.Value(0));
  const [breath] = useState(() => new Animated.Value(0));

  useEffect(() => {
    Animated.timing(swell, {
      toValue: phase === "listening" ? orbLevel(level) : 0,
      duration: 120,
      easing: Easing.out(Easing.quad),
      useNativeDriver: native,
    }).start();
  }, [level, phase, swell]);

  useEffect(() => {
    const active =
      phase === "speaking" || phase === "thinking" || phase === "replying" || phase === "starting";
    if (!active) {
      breath.setValue(0);
      return;
    }
    const period = phase === "speaking" ? 650 : 1400;
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(breath, {
          toValue: 1,
          duration: period,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: native,
        }),
        Animated.timing(breath, {
          toValue: 0,
          duration: period,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: native,
        }),
      ]),
    );
    loop.start();
    return () => loop.stop();
  }, [phase, breath]);

  const muted = phase === "muted" || phase === "idle" || phase === "error";
  const grow = Animated.add(swell, Animated.multiply(breath, phase === "speaking" ? 0.5 : 0.22));
  const scale = (base: number, gain: number) =>
    grow.interpolate({ inputRange: [0, 1.5], outputRange: [base, base + gain * 1.5] });
  const icon =
    phase === "muted"
      ? { ios: "mic.slash", android: "mic_off" }
      : phase === "listening"
        ? { ios: "mic", android: "mic" }
        : { ios: "waveform", android: "graphic_eq" };

  return (
    <View style={styles.box} accessible={false} importantForAccessibility="no-hide-descendants">
      <Animated.View
        style={[
          styles.ring,
          {
            backgroundColor: c.accent,
            opacity: muted ? 0.06 : 0.14,
            transform: [{ scale: scale(1.35, 0.5) }],
          },
        ]}
      />
      <Animated.View
        style={[
          styles.ring,
          {
            backgroundColor: c.accent,
            opacity: muted ? 0.1 : 0.28,
            transform: [{ scale: scale(1.12, 0.3) }],
          },
        ]}
      />
      <Animated.View
        style={[
          styles.core,
          { backgroundColor: c.accent, opacity: muted ? 0.45 : 1, transform: [{ scale: scale(1, 0.12) }] },
        ]}
      >
        <Icon name={icon as IconName} color={c.onAccent} size={48} />
      </Animated.View>
    </View>
  );
}

const styles = StyleSheet.create({
  box: { width: SIZE * 1.9, height: SIZE * 1.9, alignItems: "center", justifyContent: "center" },
  ring: { position: "absolute", width: SIZE, height: SIZE, borderRadius: SIZE / 2 },
  core: { width: SIZE, height: SIZE, borderRadius: SIZE / 2, alignItems: "center", justifyContent: "center" },
});
