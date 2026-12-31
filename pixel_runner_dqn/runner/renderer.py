import pygame

from runner.constants import (CLOUD_COLOR, DAY_BG, DAY_FG, GROUND, HEIGHT, HINT_COLOR, SCALE,
                              WIDTH)
from runner.hud import Hud
from runner.scenery import Scenery
from runner.sprite_set import SpriteSet
from runner.world import GameWorld


class Renderer:
    """Draws a GameWorld (+ scenery + HUD) into a pygame window.

    The game is drawn on a small 600x150 canvas and scaled up, which keeps the pixel look.
    """

    def __init__(self, scale: int = SCALE, caption: str = "Pixel Runner"):
        pygame.init()
        self.window = pygame.display.set_mode((WIDTH * scale, HEIGHT * scale))
        pygame.display.set_caption(caption)
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("couriernew,consolas,monospace", 13, bold=True)
        self.big_font = pygame.font.SysFont("couriernew,consolas,monospace", 20, bold=True)
        self.sprites = SpriteSet()

    # ------------------------------------------------------------------ frame
    def draw(self, world: GameWorld, scenery: Scenery, hud: Hud) -> None:
        """Render one frame and show it."""
        self.canvas.fill(DAY_BG)
        self._draw_clouds(scenery)
        self._draw_ground(scenery)
        for obstacle in world.obstacles:
            self._blit(self.sprites.obstacle_image(obstacle), int(obstacle.x), obstacle.bottom)
        player = world.player
        self._blit(self.sprites.player_image(player, world.frames), player.x, int(player.y))
        self._draw_hud(hud)
        frame = self._inverted() if hud.night else self.canvas
        pygame.transform.scale(frame, self.window.get_size(), self.window)
        pygame.display.flip()

    def tick(self, fps: int) -> None:
        if fps > 0:
            self.clock.tick(fps)

    def quit_requested(self) -> bool:
        """Pump the event queue; True if the window was closed or ESC pressed."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                             and event.key == pygame.K_ESCAPE):
                return True
        return False

    def close(self) -> None:
        pygame.quit()

    # ---------------------------------------------------------------- helpers
    def _blit(self, image: pygame.Surface, left: int, bottom: int) -> None:
        rect = image.get_rect(midbottom=(left + image.get_width() // 2, bottom))
        self.canvas.blit(image, rect)

    def _draw_clouds(self, scenery: Scenery) -> None:
        for cloud in scenery.clouds:
            x, y = int(cloud.x), cloud.y
            pygame.draw.rect(self.canvas, CLOUD_COLOR, (x + 8, y, 20, 6))
            pygame.draw.rect(self.canvas, CLOUD_COLOR, (x, y + 4, 46, 8))
            pygame.draw.rect(self.canvas, CLOUD_COLOR, (x + 14, y - 4, 14, 6))

    def _draw_ground(self, scenery: Scenery) -> None:
        pygame.draw.line(self.canvas, DAY_FG, (0, GROUND + 1), (WIDTH, GROUND + 1))
        for start, length in scenery.bumps:
            x = (start - scenery.ground_offset) % WIDTH
            pygame.draw.line(self.canvas, DAY_FG, (x, GROUND + 5), (x + length, GROUND + 5))

    def _draw_hud(self, hud: Hud) -> None:
        if hud.show_score:
            text = self.font.render(f"{hud.score:05d}", True, DAY_FG)
            self.canvas.blit(text, (WIDTH - text.get_width() - 10, 8))
        if hud.high_score is not None:
            text = self.font.render(f"HI {hud.high_score:05d}", True, HINT_COLOR)
            self.canvas.blit(text, (WIDTH - text.get_width() - 80, 8))
        if hud.info:
            self.canvas.blit(self.font.render(hud.info, True, HINT_COLOR), (10, 8))
        if hud.title:
            text = self.big_font.render(hud.title, True, DAY_FG)
            self.canvas.blit(text, ((WIDTH - text.get_width()) // 2, 45))
        if hud.subtitle:
            text = self.font.render(hud.subtitle, True, DAY_FG)
            y = 75 if hud.title else 55
            self.canvas.blit(text, ((WIDTH - text.get_width()) // 2, y))

    def _inverted(self) -> pygame.Surface:
        inverted = pygame.Surface((WIDTH, HEIGHT))
        inverted.fill((255, 255, 255))
        inverted.blit(self.canvas, (0, 0), special_flags=pygame.BLEND_RGB_SUB)
        return inverted
