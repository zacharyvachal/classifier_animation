import pygame
import numpy as np
from enum import Enum

# Configuration
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800
CANDLE_WIDTH = 40
CANDLE_GAP = 0
NUM_VISIBLE = 18
SCALE = 1  # Render at 2x for smoother graphics
TARGET_RETURN = 0.0005  # 0.05%
STOP_LOSS = 0.0001  # 0.03%
TICK_MS = 500  # 1 second per candle
VOLATILITY = 0.00008  # Small jumps
UPWARD_BIAS = 0.00002  # ~10 steps to reach 0.05% target

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 200, 0)
RED = (200, 0, 0)
GRAY = (100, 100, 100)
BLUE = (100, 100, 255)
YELLOW = (255, 255, 0)


class State(Enum):
    WATCHING = 1
    IN_TRADE = 2
    IN_TRADE_FAST = 3
    COMPLETE = 4
    STOPPED_OUT = 5


def generate_candle(prev_close, bias=0.0):
    """Generate OHLC candle from previous close with Gaussian movement."""
    change = np.random.normal(bias, VOLATILITY)
    close = prev_close * (1 + change)
    open_price = prev_close
    high = max(open_price, close) * (1 + abs(np.random.normal(0, VOLATILITY * 0.5)))
    low = min(open_price, close) * (1 - abs(np.random.normal(0, VOLATILITY * 0.5)))
    return {"open": open_price, "high": high, "low": low, "close": close}


def price_to_y(price, min_price, max_price):
    """Convert price to screen y coordinate (scaled)."""
    margin = 80 * SCALE
    usable_height = WINDOW_HEIGHT * SCALE - 2 * margin
    if max_price == min_price:
        return (WINDOW_HEIGHT * SCALE) // 2
    ratio = (price - min_price) / (max_price - min_price)
    return int(margin + usable_height * (1 - ratio))


def draw_candle(surface, candle, x, min_price, max_price):
    """Draw a single candlestick (scaled)."""
    open_y = price_to_y(candle["open"], min_price, max_price)
    close_y = price_to_y(candle["close"], min_price, max_price)
    high_y = price_to_y(candle["high"], min_price, max_price)
    low_y = price_to_y(candle["low"], min_price, max_price)

    color = GREEN if candle["close"] >= candle["open"] else RED
    sx = x * SCALE
    center_x = sx + (CANDLE_WIDTH * SCALE) // 2

    # Wick
    pygame.draw.line(surface, color, (center_x, high_y), (center_x, low_y), 2 * SCALE)

    # Body
    body_top = min(open_y, close_y)
    body_height = max(abs(close_y - open_y), 1)
    pygame.draw.rect(surface, color, (sx + 10 * SCALE, body_top, (CANDLE_WIDTH - 20) * SCALE, body_height))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    internal = pygame.Surface((WINDOW_WIDTH * SCALE, WINDOW_HEIGHT * SCALE))
    pygame.display.set_caption("BTC Classifier Simulation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 36 * SCALE)
    small_font = pygame.font.SysFont("Arial", 28 * SCALE)

    # Initialize candles
    base_price = 50000.0
    candles = []
    price = base_price
    for _ in range(NUM_VISIBLE):
        candle = generate_candle(price)
        candles.append(candle)
        price = candle["close"]

    state = State.WATCHING
    entry_price = None
    target_price = None
    stop_price = None
    locked_min_price = None
    locked_max_price = None
    last_tick = pygame.time.get_ticks()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    if state == State.WATCHING:
                        entry_price = candles[-1]["close"]
                        target_price = entry_price * (1 + TARGET_RETURN)
                        stop_price = entry_price * (1 - STOP_LOSS)
                        # Lock the price range
                        all_p = [c["high"] for c in candles] + [c["low"] for c in candles]
                        all_p.extend([target_price, stop_price])
                        locked_min_price = min(all_p) * 0.999
                        locked_max_price = max(all_p) * 1.001
                        state = State.IN_TRADE
                    elif state == State.IN_TRADE:
                        state = State.IN_TRADE_FAST
                    elif state in (State.COMPLETE, State.STOPPED_OUT):
                        # Reset simulation
                        candles.clear()
                        price = base_price
                        for _ in range(NUM_VISIBLE):
                            candle = generate_candle(price)
                            candles.append(candle)
                            price = candle["close"]
                        entry_price = None
                        target_price = None
                        stop_price = None
                        locked_min_price = None
                        locked_max_price = None
                        state = State.WATCHING

        # Generate new candles on tick
        now = pygame.time.get_ticks()
        tick_speed = TICK_MS // 2 if state == State.IN_TRADE_FAST else TICK_MS
        if state not in (State.COMPLETE, State.STOPPED_OUT) and now - last_tick >= tick_speed:
            last_tick = now
            bias = UPWARD_BIAS if state in (State.IN_TRADE, State.IN_TRADE_FAST) else 0.0
            new_candle = generate_candle(candles[-1]["close"], bias)
            candles.append(new_candle)
            if len(candles) > NUM_VISIBLE:
                candles.pop(0)

            # Check target and stop loss
            if state in (State.IN_TRADE, State.IN_TRADE_FAST):
                if new_candle["close"] >= target_price:
                    state = State.COMPLETE
                elif new_candle["close"] <= stop_price:
                    state = State.STOPPED_OUT

        # Calculate price range for scaling (locked once in trade)
        if locked_min_price is not None:
            min_price = locked_min_price
            max_price = locked_max_price
        else:
            all_prices = []
            for c in candles:
                all_prices.extend([c["high"], c["low"]])
            min_price = min(all_prices) * 0.999
            max_price = max(all_prices) * 1.001

        # Draw to internal surface
        internal.fill(BLACK)
        W, H = WINDOW_WIDTH * SCALE, WINDOW_HEIGHT * SCALE

        # Draw candles
        for i, candle in enumerate(candles):
            x = i * (CANDLE_WIDTH + CANDLE_GAP) + 30
            draw_candle(internal, candle, x, min_price, max_price)

        # Draw entry, target, and stop lines
        if entry_price:
            entry_y = price_to_y(entry_price, min_price, max_price)
            target_y = price_to_y(target_price, min_price, max_price)
            stop_y = price_to_y(stop_price, min_price, max_price)
            pygame.draw.line(internal, BLUE, (0, entry_y), (W, entry_y), 2 * SCALE)
            pygame.draw.line(internal, YELLOW, (0, target_y), (W, target_y), 2 * SCALE)
            pygame.draw.line(internal, RED, (0, stop_y), (W, stop_y), 2 * SCALE)

            # Labels
            entry_label = small_font.render(f"Entry: ${entry_price:.2f}", True, BLUE)
            target_label = small_font.render(f"Target: ${target_price:.2f} (+{TARGET_RETURN*100:.2f}%)", True, YELLOW)
            stop_label = small_font.render(f"Stop: ${stop_price:.2f} (-{STOP_LOSS*100:.2f}%)", True, RED)
            internal.blit(entry_label, (10 * SCALE, entry_y + 5 * SCALE))
            internal.blit(target_label, (10 * SCALE, target_y - 35 * SCALE))
            internal.blit(stop_label, (10 * SCALE, stop_y + 5 * SCALE))

        # Draw state text
        if state == State.WATCHING:
            text = font.render("Press SPACE to enter trade", True, WHITE)
            internal.blit(text, (W // 2 - text.get_width() // 2, 20 * SCALE))
        elif state in (State.IN_TRADE, State.IN_TRADE_FAST):
            current_return = (candles[-1]["close"] - entry_price) / entry_price * 100
            speed_txt = " (2x)" if state == State.IN_TRADE_FAST else ""
            text = font.render(f"IN TRADE{speed_txt} | Return: {current_return:+.3f}%", True, GREEN)
            internal.blit(text, (W // 2 - text.get_width() // 2, 20 * SCALE))
        elif state == State.COMPLETE:
            final_return = (candles[-1]["close"] - entry_price) / entry_price * 100
            text = font.render(f"SOLD | Final Return: {final_return:+.3f}%", True, YELLOW)
            internal.blit(text, (W // 2 - text.get_width() // 2, 20 * SCALE))
            sub_text = small_font.render("Press ESC to exit | Press SPACE to restart", True, GRAY)
            internal.blit(sub_text, (W // 2 - sub_text.get_width() // 2, 55 * SCALE))
        elif state == State.STOPPED_OUT:
            final_return = (candles[-1]["close"] - entry_price) / entry_price * 100
            text = font.render(f"STOPPED OUT | Loss: {final_return:+.3f}%", True, RED)
            internal.blit(text, (W // 2 - text.get_width() // 2, 20 * SCALE))
            sub_text = small_font.render("Press ESC to exit | Press SPACE to restart", True, GRAY)
            internal.blit(sub_text, (W // 2 - sub_text.get_width() // 2, 55 * SCALE))

        # Scale down and display
        pygame.transform.smoothscale(internal, (WINDOW_WIDTH, WINDOW_HEIGHT), screen)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
