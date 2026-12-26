/* Second own 2D engine for jump 3, written without looking at the first one (../jump_2d/engine.js).
 *
 * The first engine lets the car sink into stiff springs. Here there are no springs: a contact changes the speed at
 * once, by an impulse. Method: Moreau-Jean time stepping. The contacts are found in the middle of the step. Then all
 * impulses of the step are solved together, round by round (Gauss-Seidel), until these two laws hold at every contact:
 *   normal    the car leaves the contact with "bounce" times the speed of its approach, and a contact never pulls
 *   friction  Coulomb: at most friction times the normal impulse
 * Wheels are circles that roll freely. Their mass does not turn, and their friction value is the rolling resistance.
 *
 * Units: mm, g, s. x forward, y up. pitch > 0 = nose UP (the first engine counts the other way round).
 * Built and called by jump.py.
 */
#include <math.h>
#include <string.h>

enum { MAX_PIECES = 4, MAX_CORNERS = 16, WHEELS = 2, MAX_CONTACTS = 64, COLUMNS = 8 };
/* what touches: a wheel, a corner of the body, a corner of the track */
enum { WHEEL = 1, BODY_CORNER = 2, TRACK_CORNER = 3 };

typedef struct {
  double mass, inertia, com_x, com_y, gravity;
  double wheel_x[WHEELS], wheel_y, wheel_radius;
  double body_x[MAX_CORNERS], body_y[MAX_CORNERS]; /* counter-clockwise, x from the rear axle, y from the ground */
  double bounce, body_friction, rolling_resistance;
  double soft_speed;                                             /* slower approaches do not bounce */
  double x[MAX_PIECES][MAX_CORNERS], y[MAX_PIECES][MAX_CORNERS]; /* parts of the track, counter-clockwise */
  double time_step, longest;
  double start_x, start_y, start_pitch, start_vx, start_vy, start_turning;
  double lowest;              /* below this height the car has fallen */
  double fast_enough;         /* slower cars on the lower road count as stuck */
  double end_of_road;         /* x */
  double calm_time, calm_gap; /* calm: for this long both wheels within this gap of the lower road, body free */
  int body_corners, pieces, corners[MAX_PIECES], is_lower[MAX_PIECES];
  int wheels;       /* 2, or 0 for tests */
  int record_every; /* 0: nothing is recorded */
  int record_rows;
  int keep_running; /* for tests: do not stop when the result is clear */
} Settings;

typedef struct {
  double end_time, end_x, end_y, end_pitch, end_vx;
  double touch_time, touch_x, touch_pitch;       /* first contact with the lower road or the strip */
  double leave_time, leave_pitch, leave_turning; /* last contact with the upper ramp before that */
  double lowest_pitch;                           /* largest nose-down angle */
  double calm_speed;                             /* speed once the car rolls calmly on the lower road */
  double energy_gain;                            /* largest gain of energy in one step, should be about 0 */
  int outcome;                                   /* 0 past, 1 stuck, 2 fell */
  int touch_kind;
  int body_on_ramp; /* the body scraped over the edge of the upper ramp */
  int rows;
} Result;

typedef struct {
  double px, py, nx, ny, tx, ty; /* place, normal towards the car, tangent (forwards on flat ground) */
  double gap;                    /* negative: depth */
  double friction;
  double arm_n, arm_t; /* lever arms of the two impulses about the centre of mass */
  double k_n, k_t;     /* change of speed at the contact per impulse */
  double j_n, j_t;     /* the impulses */
  double wanted;       /* normal speed after the contact */
  int kind, piece;
} Contact;

/* everything that belongs to one place of the car */
typedef struct {
  double x, y, c, s; /* centre of mass, cosine and sine of the pitch */
  double wheel_x[WHEELS], wheel_y[WHEELS], body_x[MAX_CORNERS], body_y[MAX_CORNERS];
} Pose;

typedef struct {
  double box[MAX_PIECES][4];           /* left, right, low, high */
  int convex[MAX_PIECES][MAX_CORNERS]; /* corner sticks out */
  double reach;                        /* no part of the car is further from the centre of mass */
} Shapes;

/* 1 if the point is inside the polygon, then also its nearest side and the depth */
static int inside(const double *X, const double *Y, int n, double px, double py, double *depth, int *side) {
  int in = 0, best_side = -1;
  double best = 1e300;
  for (int i = 0, j = n - 1; i < n; j = i++) { /* side from corner j to corner i */
    if (((Y[i] > py) != (Y[j] > py)) && (px < (X[j] - X[i]) * (py - Y[i]) / (Y[j] - Y[i]) + X[i])) in = !in;
    double ex = X[i] - X[j], ey = Y[i] - Y[j], L2 = ex * ex + ey * ey;
    double t = ((px - X[j]) * ex + (py - Y[j]) * ey) / L2;
    if (t < 0)
      t = 0;
    else if (t > 1)
      t = 1;
    double dx = px - X[j] - t * ex, dy = py - Y[j] - t * ey, d = dx * dx + dy * dy;
    if (d < best) {
      best = d;
      best_side = j;
    }
  }
  if (!in) return 0;
  *depth = sqrt(best);
  *side = best_side;
  return 1;
}

static Shapes prepare(const Settings *P) {
  Shapes S;
  for (int k = 0; k < P->pieces; k++) {
    const double *X = P->x[k], *Y = P->y[k];
    double *box = S.box[k];
    int n = P->corners[k];
    box[0] = box[2] = 1e300;
    box[1] = box[3] = -1e300;
    for (int i = 0; i < n; i++) {
      box[0] = fmin(box[0], X[i]);
      box[1] = fmax(box[1], X[i]);
      box[2] = fmin(box[2], Y[i]);
      box[3] = fmax(box[3], Y[i]);
      int a = (i + n - 1) % n, c = (i + 1) % n;
      S.convex[k][i] = (X[i] - X[a]) * (Y[c] - Y[i]) - (Y[i] - Y[a]) * (X[c] - X[i]) > 1e-12;
    }
  }
  S.reach = 0;
  for (int i = 0; i < P->body_corners; i++)
    S.reach = fmax(S.reach, hypot(P->body_x[i] - P->com_x, P->body_y[i] - P->com_y));
  for (int i = 0; i < P->wheels; i++) {
    S.reach = fmax(S.reach, hypot(P->wheel_x[i] - P->com_x, P->wheel_y - P->com_y) + P->wheel_radius);
  }
  S.reach += 0.3;
  return S;
}

static void place_car(const Settings *P, Pose *pose) {
  double c = pose->c, s = pose->s;
  for (int i = 0; i < P->wheels; i++) {
    double u = P->wheel_x[i] - P->com_x, w = P->wheel_y - P->com_y;
    pose->wheel_x[i] = pose->x + c * u - s * w;
    pose->wheel_y[i] = pose->y + s * u + c * w;
  }
  for (int i = 0; i < P->body_corners; i++) {
    double u = P->body_x[i] - P->com_x, w = P->body_y[i] - P->com_y;
    pose->body_x[i] = pose->x + c * u - s * w;
    pose->body_y[i] = pose->y + s * u + c * w;
  }
}

/* wheel i against the sides and outer corners of piece k */
static int wheel_contacts(const Settings *P, const Shapes *S, const Pose *pose, int k, int i, Contact *C, int nc,
                          double *wheel_gap) {
  const double *X = P->x[k], *Y = P->y[k], *box = S->box[k];
  int n = P->corners[k];
  double cx = pose->wheel_x[i], cy = pose->wheel_y[i], r = P->wheel_radius, near = r + 0.2;
  if (cx + near < box[0] || cx - near > box[1] || cy + near < box[2] || cy - near > box[3]) return nc;
  for (int j = 0; j < n; j++) {
    int a = (j + 1) % n;
    double ex = X[a] - X[j], ey = Y[a] - Y[j], L = sqrt(ex * ex + ey * ey);
    ex /= L;
    ey /= L;
    /* outward normal (ey, -ex) */
    double u = (cx - X[j]) * ex + (cy - Y[j]) * ey, d = (cx - X[j]) * ey - (cy - Y[j]) * ex;
    double nx = 0, ny = 0, gx = 0, gy = 0, gap = 1e9;
    int hit = 0;
    if (u >= 0 && u < L) {
      if (d > 0 && d < near) {
        hit = 1;
        nx = ey;
        ny = -ex;
        gap = d - r;
        gx = X[j] + u * ex;
        gy = Y[j] + u * ey;
      }
    } else if (u < 0 && S->convex[k][j]) { /* corner j, if the wheel is beyond the side before it as well */
      int p = (j + n - 1) % n;
      double fx = X[j] - X[p], fy = Y[j] - Y[p];
      if ((cx - X[j]) * fx + (cy - Y[j]) * fy >= 0) {
        double dd = hypot(cx - X[j], cy - Y[j]);
        if (dd > 1e-9 && dd < near) {
          hit = 1;
          nx = (cx - X[j]) / dd;
          ny = (cy - Y[j]) / dd;
          gap = dd - r;
          gx = X[j];
          gy = Y[j];
        }
      }
    }
    if (!hit) continue;
    if (P->is_lower[k] && gap < wheel_gap[i]) wheel_gap[i] = gap;
    if (gap <= 0 && nc < MAX_CONTACTS) {
      C[nc++] = (Contact){.px = gx, .py = gy, .nx = nx, .ny = ny, .gap = gap, .kind = WHEEL, .piece = k};
      C[nc - 1].friction = P->rolling_resistance;
    }
  }
  return nc;
}

/* corners of the body inside piece k, and corners of the piece inside the body */
static int body_contacts(const Settings *P, const Shapes *S, const Pose *pose, int k, Contact *C, int nc) {
  const double *X = P->x[k], *Y = P->y[k], *box = S->box[k];
  int n = P->corners[k], side;
  double depth;
  for (int i = 0; i < P->body_corners; i++) {
    double px = pose->body_x[i], py = pose->body_y[i];
    if (px < box[0] || px > box[1] || py < box[2] || py > box[3]) continue;
    if (inside(X, Y, n, px, py, &depth, &side) && nc < MAX_CONTACTS) {
      int a = (side + 1) % n;
      double ex = X[a] - X[side], ey = Y[a] - Y[side], L = sqrt(ex * ex + ey * ey);
      C[nc++] =
          (Contact){.px = px, .py = py, .nx = ey / L, .ny = -ex / L, .gap = -depth, .kind = BODY_CORNER, .piece = k};
      C[nc - 1].friction = P->body_friction;
    }
  }
  double c = pose->c, s = pose->s;
  for (int i = 0; i < n; i++) {
    if (!S->convex[k][i]) continue;
    double ux = X[i] - pose->x, uy = Y[i] - pose->y;
    if (ux * ux + uy * uy > S->reach * S->reach) continue;
    double lx = c * ux + s * uy + P->com_x, ly = -s * ux + c * uy + P->com_y; /* seen from the car */
    if (inside(P->body_x, P->body_y, P->body_corners, lx, ly, &depth, &side) && nc < MAX_CONTACTS) {
      int a = (side + 1) % P->body_corners;
      double ex = P->body_x[a] - P->body_x[side], ey = P->body_y[a] - P->body_y[side], L = sqrt(ex * ex + ey * ey);
      double nlx = -ey / L, nly = ex / L; /* minus the outward normal of the body */
      C[nc++] = (Contact){.px = X[i], .py = Y[i], .gap = -depth, .kind = TRACK_CORNER, .piece = k};
      C[nc - 1].nx = c * nlx - s * nly;
      C[nc - 1].ny = s * nlx + c * nly;
      C[nc - 1].friction = P->body_friction;
    }
  }
  return nc;
}

/* impulses of one step. Changes the speeds v = {vx, vy, turning}; returns the gain of energy */
static double solve_impulses(const Settings *P, const Pose *pose, Contact *C, int nc, const double before[3],
                             double v[3]) {
  const double im = 1.0 / P->mass, iI = 1.0 / P->inertia;
  for (int i = 0; i < nc; i++) {
    Contact *K = &C[i];
    K->tx = K->ny;
    K->ty = -K->nx;
    double rx = K->px - pose->x, ry = K->py - pose->y;
    K->arm_n = rx * K->ny - ry * K->nx;
    K->arm_t = rx * K->ty - ry * K->tx;
    K->k_n = im + K->arm_n * K->arm_n * iI;
    K->k_t = im + K->arm_t * K->arm_t * iI;
    double approach = K->nx * before[0] + K->ny * before[1] + K->arm_n * before[2];
    K->wanted = approach < -P->soft_speed ? -P->bounce * approach : 0;
    K->j_n = K->j_t = 0;
  }
  double energy = 0.5 * P->mass * (v[0] * v[0] + v[1] * v[1]) + 0.5 * P->inertia * v[2] * v[2];
  for (int round = 0; round < 2000; round++) {
    double change = 0;
    for (int i = 0; i < nc; i++) {
      Contact *K = &C[i];
      double vn = K->nx * v[0] + K->ny * v[1] + K->arm_n * v[2];
      double j = K->j_n - (vn - K->wanted) / K->k_n;
      if (j < 0) j = 0;
      double d = j - K->j_n;
      K->j_n = j;
      v[0] += d * K->nx * im;
      v[1] += d * K->ny * im;
      v[2] += d * K->arm_n * iI;
      if (fabs(d) * K->k_n > change) change = fabs(d) * K->k_n;
      double vt = K->tx * v[0] + K->ty * v[1] + K->arm_t * v[2], most = K->friction * K->j_n;
      j = K->j_t - vt / K->k_t;
      if (j > most)
        j = most;
      else if (j < -most)
        j = -most;
      d = j - K->j_t;
      K->j_t = j;
      v[0] += d * K->tx * im;
      v[1] += d * K->ty * im;
      v[2] += d * K->arm_t * iI;
      if (fabs(d) * K->k_t > change) change = fabs(d) * K->k_t;
    }
    if (change < 1e-9) break;
  }
  return 0.5 * P->mass * (v[0] * v[0] + v[1] * v[1]) + 0.5 * P->inertia * v[2] * v[2] - energy;
}

/* One jump. rows: room for record_rows x COLUMNS numbers: time, x, y, pitch, vx, vy, turning, energy */
void jump2d(const Settings *P, Result *R, double *rows) {
  memset(R, 0, sizeof(*R));
  R->touch_time = -1;
  R->calm_speed = NAN;
  const Shapes S = prepare(P);
  const double dt = P->time_step, half = 0.5 * dt, im = 1.0 / P->mass, iI = 1.0 / P->inertia;
  double x = P->start_x, y = P->start_y, pitch = P->start_pitch;
  double v[3] = {P->start_vx, P->start_vy, P->start_turning};
  double last_not_calm = 0, last_moved = 0;
  int slow = 0, calm = 0;
  R->lowest_pitch = pitch;
  long steps = (long)(P->longest / dt + 0.5);
  for (long step = 0; step < steps; step++) {
    double t = step * dt;
    if (P->record_every > 0 && step % P->record_every == 0 && R->rows < P->record_rows) {
      double *r = rows + COLUMNS * R->rows++;
      r[0] = t;
      r[1] = x;
      r[2] = y;
      r[3] = pitch;
      memcpy(r + 4, v, sizeof(v));
      r[7] = 0.5 * P->mass * (v[0] * v[0] + v[1] * v[1]) + 0.5 * P->inertia * v[2] * v[2] + P->mass * P->gravity * y;
    }

    /* contacts in the middle of the step */
    double middle = pitch + half * v[2];
    Pose pose = {.x = x + half * v[0], .y = y + half * v[1], .c = cos(middle), .s = sin(middle)};
    Contact C[MAX_CONTACTS];
    int nc = 0, placed = 0;
    double wheel_gap[WHEELS] = {1e9, 1e9};
    for (int k = 0; k < P->pieces; k++) {
      const double *box = S.box[k];
      if (pose.x + S.reach < box[0] || pose.x - S.reach > box[1] || pose.y + S.reach < box[2] ||
          pose.y - S.reach > box[3])
        continue;
      if (!placed) place_car(P, &pose);
      placed = 1;
      for (int i = 0; i < P->wheels; i++) nc = wheel_contacts(P, &S, &pose, k, i, C, nc, wheel_gap);
      nc = body_contacts(P, &S, &pose, k, C, nc);
    }

    /* speeds after gravity and impulses */
    double before[3] = {v[0], v[1], v[2]};
    v[1] = v[1] - dt * P->gravity;
    int body_touches = 0;
    if (nc) {
      double gain = solve_impulses(P, &pose, C, nc, before, v);
      if (gain > R->energy_gain) R->energy_gain = gain;
      for (int i = 0; i < nc; i++) {
        const Contact *K = &C[i];
        if (K->kind != WHEEL) body_touches = 1;
        if (K->j_n <= 0) continue;
        if (P->is_lower[K->piece]) {
          if (R->touch_time >= 0) continue;
          R->touch_time = t + half;
          R->touch_x = K->px;
          R->touch_pitch = middle;
          R->touch_kind = K->kind;
        } else {
          if (K->kind != WHEEL) R->body_on_ramp = 1;
          if (R->touch_time >= 0) continue;
          R->leave_time = t + half;
          R->leave_pitch = middle;
          R->leave_turning = v[2];
        }
      }
    }
    x = pose.x + half * v[0];
    y = pose.y + half * v[1];
    pitch = middle + half * v[2];
    /* a contact that has sunk in is pushed out slowly, without changing the speed */
    for (int i = 0; i < nc; i++) {
      const Contact *K = &C[i];
      double depth = -K->gap - 1e-4;
      if (depth <= 0) continue;
      double l = 0.1 * depth / (im + K->arm_n * K->arm_n * iI);
      x += l * K->nx * im;
      y += l * K->ny * im;
      pitch += l * K->arm_n * iI;
    }
    if (pitch < R->lowest_pitch) R->lowest_pitch = pitch;

    /* is the jump decided? */
    double now = t + dt;
    int good = !body_touches;
    for (int i = 0; i < P->wheels; i++) {
      if (wheel_gap[i] > P->calm_gap) good = 0;
    }
    if (!good) last_not_calm = now;
    if (v[0] * v[0] + v[1] * v[1] + P->inertia * im * v[2] * v[2] > 9.0) last_moved = now; /* faster than 3 mm/s */
    R->end_time = now;
    R->end_x = x;
    R->end_y = y;
    R->end_pitch = pitch;
    R->end_vx = v[0];
    if (y < P->lowest) {
      R->outcome = 2;
      if (!P->keep_running || y < P->lowest - 50) return;
    }
    if (!calm && now - last_not_calm >= P->calm_time) {
      calm = 1;
      R->calm_speed = v[0];
      if (v[0] > P->fast_enough) {
        R->outcome = 0;
        if (!P->keep_running) return;
      } else {
        slow = 1;
      }
    }
    if (x > P->end_of_road) {
      if (calm) {
        R->outcome = slow;
      } else {
        R->outcome = cos(pitch) > 0.7 && v[0] > P->fast_enough ? 0 : (cos(pitch) > 0 ? 1 : 2);
        R->calm_speed = v[0];
      }
      return;
    }
    if (now - last_moved > 0.1) { /* at rest */
      R->outcome = cos(pitch) > 0 ? 1 : 2;
      return;
    }
  }
  if (calm && !slow)
    R->outcome = 0;
  else
    R->outcome = cos(pitch) > 0 ? 1 : 2;
}

/* so that jump.py can check that both sides agree on the two structures */
void sizes(int *out) {
  out[0] = sizeof(Settings);
  out[1] = sizeof(Result);
}
