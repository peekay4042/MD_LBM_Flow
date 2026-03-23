import numpy as np
import pygame
import sys

# =============================
# Parametry
# =============================
NX, NY = 128, 128
TAU = 0.6
DT = 1.0
NSTEPS = 20000
V_MAX = 0.5  # skala kolorów
FPS = 30   # np. 20–40
paused = True

# =============================
# D2Q9
# =============================
C = np.array([
    [0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
    [1, 1], [-1, 1], [-1, -1], [1, -1]
])

W = np.array([4/9] + [1/9]*4 + [1/36]*4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])

# =============================
# Pola
# =============================
f = np.zeros((9, NX, NY))
rho = np.ones((NX, NY))
u = np.zeros((2, NX, NY))

rho[:NX//4, :] = 1.0
rho[NX//4:, :] = 0.95

def feq(rho, u):
    fe = np.zeros_like(f)
    u2 = u[0]**2 + u[1]**2
    for i in range(9):
        cu = C[i,0]*u[0] + C[i,1]*u[1]
        fe[i] = W[i]*rho*(1 + 3*cu + 4.5*cu**2 - 1.5*u2)
    return fe

f = feq(rho, u)

# =============================
# Ściany
# =============================
solid = np.zeros((NX, NY), dtype=bool)

solid[0,:] = solid[-1,:] = True
solid[:,0] = solid[:,-1] = True

#wall_x = NX // 4
#gap = int(0.2 * NY)
#solid[wall_x,:] = True
#solid[wall_x, NY//2-gap//2:NY//2+gap//2] = False

# =============================
# Pygame
# =============================
pygame.init()
pygame.font.init()
scale = 4
screen = pygame.display.set_mode((2*NX*scale, NY*scale))
pygame.display.set_caption("LBM D2Q9 - Przepływ | Igor Korab")
clock = pygame.time.Clock()
font = pygame.font.SysFont("consolas", 18)
SAT = 2.0
GAMMA = 0.5

def color_map(v, vmax):
    c = int(255 * abs(v) / vmax)
    c = min(255, int((c / 255) ** GAMMA * 255 * SAT))

    if v > 0:
        return (c, 0, 0)
    else:
        return (0, 0, c)


def draw(field, offset_x):
    for x in range(NX):
        for y in range(NY):
            if solid[x, y]:
                col = (230, 230, 230)  # ściany
            else:
                col = color_map(field[x, y], 0.5)
            pygame.draw.rect(
                screen, col,
                (offset_x + x*scale, (NY-y-1)*scale, scale, scale)
            )

# =============================
# Pętla główna
# =============================
step = 0
running = True

while running and step < NSTEPS:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            running = False

        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_SPACE:
                paused = not paused
            if e.key == pygame.K_ESCAPE:
                running = False
    if not paused:
        rho = np.sum(f, axis=0)
        u[:] = 0.0
        for i in range(9):
            u[0] += f[i]*C[i,0]
            u[1] += f[i]*C[i,1]
        u /= rho
        u[:, solid] = 0

        f += (DT/TAU) * (feq(rho, u) - f)

        f_new = np.zeros_like(f)
        for i in range(9):
            f_new[i] = np.roll(np.roll(f[i], C[i,0], 0), C[i,1], 1)
        f = f_new

        for i in range(9):
            f[i, solid] = f[OPP[i], solid]

        step += 1

    # ---- wizualizacja ----
    screen.fill((0, 0, 0))
    draw(u[0], 0)
    draw(u[1], NX * scale)

    # licznik iteracji + status
    status = "PAUZA" if paused else "RUN"
    text = font.render(f"Iteracja: {step}   [{status}]", True, (255, 255, 255))
    screen.blit(text, (10, 10))

    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()
sys.exit(0)