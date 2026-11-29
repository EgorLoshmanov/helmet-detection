from __future__ import annotations

from pathlib import Path


class Peripheral:
    """Supervisor-owned outputs; optional UART heartbeat and bounded sound.

    Outputs fail independently. A broken one is dropped and reported through
    ``error``, which the supervisor turns into a FAULT, while the outputs that
    still work keep signalling that FAULT instead of going dark.
    """

    def __init__(self, led: Path | None, uart: str | None, max_sound: float) -> None:
        self.led = led
        self.serial = None
        self.max_sound = max_sound
        self.error = ""
        self.last_light = None
        self.last_message = None
        self.last_sent = -100.0
        self.alarm_started = None
        if uart:
            try:
                import serial
                self.serial = serial.Serial(uart, 115200, timeout=0.1, write_timeout=0.2)
            except Exception as exc:
                self._report(f"UART initialization failed: {exc}")

    def _report(self, message: str) -> None:
        # The first failure is the cause; later ones are usually its consequence.
        if not self.error:
            self.error = message

    def _drop_serial(self) -> None:
        serial, self.serial = self.serial, None
        try:
            serial.close()
        except Exception:
            pass

    def update(self, state: str, now: float) -> bool:
        alarm = state == "ALARM"
        if alarm:
            if self.alarm_started is None:
                self.alarm_started = now
        else:
            self.alarm_started = None
        sound = alarm and now - self.alarm_started < self.max_sound
        fault = state == "FAULT"
        light = alarm or (fault and int(now * 2) % 2 == 0)
        if self.led and light != self.last_light:
            try:
                self.led.write_text("1" if light else "0", encoding="ascii")
                self.last_light = light
            except Exception as exc:
                self.led = None
                self._report(f"LED write failed: {exc}")
        if self.error:
            # A known output failure is a FAULT for every remaining output, also
            # in the pass that discovered it: never send the stale SAFE record.
            alarm = sound = False
            fault = True
        if self.serial:
            # ALARM carries the state for the whole episode; SOUND only the bounded
            # buzzer window, so the controller's light outlives the sound limit.
            message = f"ALARM:{int(alarm)}\nSOUND:{int(sound)}\nFAULT:{int(fault)}\n"
            if message != self.last_message or now - self.last_sent >= 1:
                try:
                    self.serial.write(message.encode("ascii"))
                    self.last_message, self.last_sent = message, now
                except Exception as exc:
                    self._drop_serial()
                    self._report(f"UART write failed: {exc}")
        return sound

    def close(self) -> None:
        """Turn the light off and tell the controller that monitoring stopped."""
        errors = []
        if self.led:
            try:
                self.led.write_text("0", encoding="ascii")
            except Exception as exc:
                errors.append(f"LED: {exc}")
        if self.serial:
            # FAULT:1, not 0: nobody is watching the scene any more, and the
            # controller's watchdog would report the same three seconds later.
            try:
                self.serial.write(b"ALARM:0\nSOUND:0\nFAULT:1\n")
            except Exception as exc:
                errors.append(f"UART: {exc}")
            self._drop_serial()
        if errors:
            raise RuntimeError("; ".join(errors))
