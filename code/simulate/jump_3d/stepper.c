/* Time steps of the 3D jump simulation, around the MuJoCo library (made for version 4.2.0).
 *
 * MuJoCo finds the contacts and solves the equations of motion. Three things are replaced or added here, because the
 * built-in versions gave wrong results for a small car that hits the edge of a road at about 1 m/s:
 *
 * 1. Sliding friction. MuJoCo pushes a sliding contact apart: a car that slides fast bounces back with up to 0.59 of
 *    its speed instead of 0.40 (benchmarks/simulation_engines/friction_rebound.py shows it). Here friction follows
 *    Coulomb's law exactly, see friction_without_lift().
 * 2. A wheel on the edge of a road. MuJoCo returns one contact point somewhere on the line where they meet. Here the
 *    two ends of that line are used, see wheel_on_edge().
 * 3. Rolling resistance: a torque on every wheel, proportional to the load on it, see one_step().
 *
 * Units: mm, g, s. Built and called by stepper.py. The buffers are static, so use several processes, not threads.
 */
#include <math.h>
#include <mujoco/mujoco.h>
#include <stdlib.h>
#include <string.h>

#define LOG_COLUMNS 14 /* time, position (3), quaternion (4), velocity (3), turning rate (3) */

typedef struct {
  int body, wheel_dof[4], wheel_geom[4]; /* where the car and its wheels are in the model */
  double roll_arm;                       /* rolling resistance times wheel radius, mm */
  double spin_smooth;                    /* rad/s; a slower wheel gets less resistance, so that it can stand still */
  int max_rounds;                        /* friction: at most this many rounds per time step ... */
  double tolerance;                      /* ... or until the change is this small */
  int exact_friction;                    /* 1: Coulomb's law, 0: MuJoCo's own friction */
  double friction_damping;               /* 1/s; how fast a sliding contact is braked, 0: MuJoCo's own value */
} Settings;

/* counters for speed tests: solver calls, time steps, steps without convergence, wheel contacts split into two */
static long n_solve = 0, n_step = 0, n_not_converged = 0, n_split = 0;

void jump3d_counters(double *out) {
  out[0] = n_solve;
  out[1] = n_step;
  out[2] = n_not_converged;
  out[3] = n_split;
  n_solve = n_step = n_not_converged = n_split = 0;
}

/* ---- wheel (cylinder) against an edge that runs across the road ----
 * MuJoCo returns one point at an arbitrary place of the line of contact. It is replaced by the two ends of the common
 * line, each with its own depth and normal. The track parts carry the direction of their edges and their extent along
 * it in the five user numbers of the geom (see track_and_car.py). */
static mjfCollision mujoco_cylinder_mesh = 0;

static int wheel_on_edge(const mjModel *m, mjData *d, mjPreContact *con, int g1, int g2, mjtNum margin) {
  int n = mujoco_cylinder_mesh(m, d, con, g1, g2, margin);
  if (n != 1 || m->nuser_geom < 5) return n;
  const mjtNum *edge = m->geom_user + m->nuser_geom * g2; /* direction (3), extent from, extent to */
  if (edge[3] >= edge[4]) return n;
  const mjtNum *R1 = d->geom_xmat + 9 * g1, *c = d->geom_xpos + 3 * g1;
  mjtNum a[3] = {R1[2], R1[5], R1[8]}, u[3], e[3], q[3];         /* a: axis of the wheel, u: direction of the edge */
  double R = m->geom_size[3 * g1], h = m->geom_size[3 * g1 + 1]; /* radius and half width of the wheel */
  int b = m->geom_bodyid[g2];
  mju_mulMatVec3(u, d->xmat + 9 * b, edge);
  double au = mju_dot3(a, u), na = mju_dot3(con->normal, a);
  if (fabs(au) < 0.9 || fabs(na) > 0.05) return n; /* the wheel does not lie along the edge */
  for (int i = 0; i < 3; i++) e[i] = con->pos[i] + con->normal[i] * con->dist / 2; /* point on the edge */
  double s0 = 0, z0 = 0;
  for (int i = 0; i < 3; i++) {
    s0 += (e[i] - d->xpos[3 * b + i]) * u[i];
    z0 += (e[i] - c[i]) * a[i];
  }
  /* the common line runs from lo to hi, counted from the point e */
  double lo = edge[3] - s0, hi = edge[4] - s0, w1 = (-h - z0) / au, w2 = (h - z0) / au;
  if (w1 > w2) {
    double t = w1;
    w1 = w2;
    w2 = t;
  }
  if (w1 > lo) lo = w1;
  if (w2 < hi) hi = w2;
  if (hi - lo < 0.02) return n;
  mjPreContact o[2];
  int k = 0;
  for (int j = 0; j < 2; j++) {
    double s = j ? hi : lo, z = 0, r = 0;
    mjtNum p[3];
    for (int i = 0; i < 3; i++) {
      p[i] = e[i] + s * u[i];
      q[i] = p[i] - c[i];
      z += q[i] * a[i];
    }
    for (int i = 0; i < 3; i++) {
      q[i] -= z * a[i];
      r += q[i] * q[i];
    }
    r = sqrt(r);
    double di = r - R;
    if (di > margin || r < 1e-6) continue;
    o[k] = *con;
    o[k].dist = di;
    for (int i = 0; i < 3; i++) {
      o[k].normal[i] = q[i] / r;
      o[k].pos[i] = p[i] - o[k].normal[i] * di / 2;
      o[k].tangent[i] = 0;
    }
    if (mju_dot3(o[k].normal, con->normal) < 0.99) continue;
    k++;
  }
  if (k < 2) return n;
  con[0] = o[0];
  con[1] = o[1];
  n_split++;
  return 2;
}

/* 1: use the two ends of the common line, 0: MuJoCo's single point */
void jump3d_two_point_edge(int on) {
  if (!mujoco_cylinder_mesh) mujoco_cylinder_mesh = mjCOLLISIONFUNC[mjGEOM_CYLINDER][mjGEOM_MESH];
  mjCOLLISIONFUNC[mjGEOM_CYLINDER][mjGEOM_MESH] = on ? wheel_on_edge : mujoco_cylinder_mesh;
}

/* ---- Coulomb friction ----
 * MuJoCo solves a convex problem. The price: a contact that slides must also separate, by friction times sliding. The
 * cure is to ask for exactly that much less separation. This shift depends on the solution, so the step is solved again
 * and again until the shift no longer changes: a fixed point x = g(x) with one number x per contact. Anderson
 * acceleration (a mix of the last rounds) makes this fast; without a history a simple damped step is taken. */
static void friction_without_lift(const mjModel *m, mjData *d, const Settings *set) {
  enum { MAX_CONTACTS = 64, DEPTH = 5 };
  static mjtNum *aref = 0, *jacc = 0; /* wanted and actual acceleration of every constraint row */
  static int room = 0;
  static double x[MAX_CONTACTS], g[MAX_CONTACTS], f[MAX_CONTACTS], f_old[MAX_CONTACTS], g_old[MAX_CONTACTS];
  static double df[DEPTH][MAX_CONTACTS], dg[DEPTH][MAX_CONTACTS];
  int nefc = d->nefc;
  if (nefc > room) {
    room = 2 * nefc + 64;
    aref = realloc(aref, room * sizeof(mjtNum));
    jacc = realloc(jacc, room * sizeof(mjtNum));
  }
  memcpy(aref, d->efc_aref, nefc * sizeof(mjtNum));
  double scale = 0;
  for (int c = 0; c < d->ncon; c++) {
    int a = d->contact[c].efc_address;
    if (a >= 0 && fabs(aref[a]) > scale) scale = fabs(aref[a]);
  }
  double tol = set->tolerance * (scale + 9810.0);
  int row[MAX_CONTACTS], nc = 0, n_hist = 0, next = 0, it;
  double best = 1e300;
  const mjContact *contact[MAX_CONTACTS];
  for (int c = 0; c < d->ncon && nc < MAX_CONTACTS; c++) {
    const mjContact *k = d->contact + c;
    if (k->efc_address >= 0 && k->dim >= 3) {
      row[nc] = k->efc_address;
      contact[nc] = k;
      x[nc] = 0;
      nc++;
    }
  }
  for (it = 0; it < set->max_rounds; it++) {
    mj_mulJacVec(m, d, jacc, d->qacc);
    double change = 0;
    for (int c = 0; c < nc; c++) {
      int a = row[c];
      double T = 0;
      for (int j = 1; j < contact[c]->dim; j++) {
        double u = (jacc[a + j] - aref[a + j]) * contact[c]->friction[j - 1];
        T += u * u;
      }
      g[c] = sqrt(T);
      f[c] = g[c] - x[c];
      if (d->efc_force[a] > 0 || jacc[a] < aref[a]) {
        if (fabs(f[c]) > change) change = fabs(f[c]);
      } else { /* open contact: its shift does not matter */
        f[c] = 0;
        x[c] = g[c];
      }
    }
    if (change < tol) break;
    if (it > 0) {
      for (int c = 0; c < nc; c++) {
        df[next][c] = f[c] - f_old[c];
        dg[next][c] = g[c] - g_old[c];
      }
      next = (next + 1) % DEPTH;
      if (n_hist < DEPTH) n_hist++;
    }
    memcpy(f_old, f, sizeof(double) * nc);
    memcpy(g_old, g, sizeof(double) * nc);
    if (change > 4 * best) { /* a bad step: forget the history */
      n_hist = 0;
      next = 0;
    }
    if (change < best) best = change;
    if (n_hist > 0) { /* least squares over the last rounds, solved by elimination */
      double A[DEPTH][DEPTH + 1], gam[DEPTH], tr = 0;
      for (int i = 0; i < n_hist; i++) {
        for (int j = 0; j < n_hist; j++) {
          double q = 0;
          for (int c = 0; c < nc; c++) q += df[i][c] * df[j][c];
          A[i][j] = q;
        }
        double q = 0;
        for (int c = 0; c < nc; c++) q += df[i][c] * f[c];
        A[i][n_hist] = q;
        tr += A[i][i];
      }
      for (int i = 0; i < n_hist; i++) A[i][i] += 1e-9 * tr + 1e-300;
      for (int i = 0; i < n_hist; i++) {
        for (int r = i + 1; r < n_hist; r++) {
          double q = A[r][i] / A[i][i];
          for (int j = i; j <= n_hist; j++) A[r][j] -= q * A[i][j];
        }
      }
      for (int i = n_hist - 1; i >= 0; i--) {
        double q = A[i][n_hist];
        for (int j = i + 1; j < n_hist; j++) q -= A[i][j] * gam[j];
        gam[i] = q / A[i][i];
      }
      for (int c = 0; c < nc; c++) {
        double q = g[c];
        for (int i = 0; i < n_hist; i++) q -= gam[i] * dg[i][c];
        x[c] = q > 0 ? q : 0;
      }
    } else {
      for (int c = 0; c < nc; c++) x[c] = x[c] + 0.6 * (g[c] - x[c]);
    }
    for (int c = 0; c < nc; c++) d->efc_aref[row[c]] = aref[row[c]] - x[c];
    mj_fwdConstraint(m, d);
    n_solve++;
  }
  if (it == set->max_rounds) n_not_converged++;
}

/* one time step; load = normal force on the four wheels, from the last step and for the next one */
static void one_step(const mjModel *m, mjData *d, const Settings *set, double *load) {
  mj_step1(m, d);
  for (int i = 0; i < 4; i++) {
    double w = d->qvel[set->wheel_dof[i]];
    d->qfrc_applied[set->wheel_dof[i]] = -set->roll_arm * load[i] * tanh(w / set->spin_smooth);
  }
  mj_fwdActuation(m, d);
  mj_fwdAcceleration(m, d);
  if (set->friction_damping > 0) {
    for (int c = 0; c < d->ncon; c++) {
      const mjContact *k = d->contact + c;
      int a = k->efc_address;
      if (a < 0) continue;
      for (int j = 1; j < k->dim; j++) d->efc_aref[a + j] = -set->friction_damping * d->efc_vel[a + j];
    }
  }
  mj_fwdConstraint(m, d);
  n_step++;
  n_solve++;
  if (set->exact_friction && d->ncon && d->nefc) friction_without_lift(m, d, set);
  for (int i = 0; i < 4; i++) load[i] = 0;
  for (int c = 0; c < d->ncon; c++) {
    const mjContact *k = d->contact + c;
    int a = k->efc_address;
    if (a < 0) continue;
    for (int i = 0; i < 4; i++) {
      if (k->geom[0] == set->wheel_geom[i] || k->geom[1] == set->wheel_geom[i]) {
        const mjtNum *R = d->geom_xmat + 9 * set->wheel_geom[i];
        double na = k->frame[0] * R[2] + k->frame[1] * R[5] + k->frame[2] * R[8];
        if (fabs(na) < 0.7) load[i] += d->efc_force[a]; /* only the tread, not the side of the wheel */
      }
    }
  }
  if (m->opt.integrator == mjINT_EULER)
    mj_Euler(m, d);
  else
    mj_implicit(m, d);
}

static Settings read_settings(const mjModel *m, const double *q, double *load) {
  static const char *joint[4] = {"jrR", "jrL", "jfR", "jfL"}; /* rear right, rear left, front right, front left */
  static const char *geom[4] = {"wrR", "wrL", "wfR", "wfL"};
  Settings s;
  s.roll_arm = q[0];
  s.spin_smooth = q[1];
  s.max_rounds = (int)q[2];
  s.tolerance = q[3];
  s.exact_friction = (int)q[4];
  s.friction_damping = q[5];
  s.body = mj_name2id(m, mjOBJ_BODY, "car");
  for (int i = 0; i < 4; i++) {
    s.wheel_dof[i] = m->jnt_dofadr[mj_name2id(m, mjOBJ_JOINT, joint[i])];
    s.wheel_geom[i] = mj_name2id(m, mjOBJ_GEOM, geom[i]);
    load[i] = 35.0 * 9810 / 4; /* the car stands at the start: a quarter of its weight on every wheel */
  }
  return s;
}

/* a fixed number of steps without a log, for tests */
void jump3d_steps(const mjModel *m, mjData *d, const double *settings, int n) {
  double load[4];
  Settings set = read_settings(m, settings, load);
  for (int i = 0; i < n; i++) one_step(m, d, &set, load);
}

/* One jump until a stop rule is met. Writes every "every"-th step into log, returns the number of rows.
 * stop: lowest height, end of the road, longest time, time at rest, speed that counts as rest,
 *       time in calm rolling, turning rate and speed across the road that count as calm
 * why:  1 fell, 2 end of the road, 3 time is up, 4 at rest, 5 rolls calmly on the lower road, 6 log full */
int jump3d_run(const mjModel *m, mjData *d, const double *settings, int every, double *log, int max_rows,
               const double *stop, int *why) {
  double load[4], t_moved = 0, t_not_calm = 0, t_wheel[4] = {-1, -1, -1, -1};
  Settings set = read_settings(m, settings, load);
  int rows = 0;
  *why = 0;
  for (long n = 0;; n++) {
    double t = d->time;
    one_step(m, d, &set, load);
    for (int c = 0; c < d->ncon; c++) {
      const mjContact *k = d->contact + c;
      if (k->efc_address < 0 || d->efc_force[k->efc_address] <= 0) continue;
      for (int i = 0; i < 4; i++) {
        if (k->geom[0] == set.wheel_geom[i] || k->geom[1] == set.wheel_geom[i]) t_wheel[i] = t;
      }
    }
    if (n % every || rows >= max_rows) continue;
    double *r = log + LOG_COLUMNS * rows++;
    mjtNum v[6]; /* turning rate, velocity */
    /* position and attitude belong to the time t, the velocity is one step younger */
    mj_objectVelocity(m, d, mjOBJ_XBODY, set.body, v, 0);
    r[0] = t;
    memcpy(r + 1, d->xpos + 3 * set.body, 3 * sizeof(double));
    memcpy(r + 4, d->xquat + 4 * set.body, 4 * sizeof(double));
    memcpy(r + 8, v + 3, 3 * sizeof(double));
    memcpy(r + 11, v, 3 * sizeof(double));
    if (r[1] != r[1]) break; /* not a number: the calculation blew up */
    double motion = fabs(v[3]) + fabs(v[4]) + fabs(v[5]) + 10 * (fabs(v[0]) + fabs(v[1]) + fabs(v[2]));
    if (motion > stop[4]) t_moved = t;
    /* calm: all four wheels touched within the last 4 ms, hardly any turning, hardly any speed across the road surface,
     * rear axle (22 mm behind and 3 mm below the centre of mass) behind the edge of the lower road, car upright */
    const mjtNum *R = d->xmat + 9 * set.body;
    double slope = r[1] < 260 ? -0.01 : -0.05, rear = r[1] - 22.0 * R[0] - 3.0 * R[1];
    double turning = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    int four = 1;
    for (int i = 0; i < 4; i++) {
      if (t - t_wheel[i] > 4e-3) four = 0;
    }
    if (!(four && turning < stop[6] && fabs(v[4] - slope * v[3]) < stop[7] && rear > 62 && R[4] > 0.9)) t_not_calm = t;
    if (r[2] < stop[0])
      *why = 1;
    else if (r[1] > stop[1])
      *why = 2;
    else if (t > stop[2])
      *why = 3;
    else if (t - t_moved > stop[3])
      *why = 4;
    else if (t - t_not_calm > stop[5])
      *why = 5;
    else if (rows >= max_rows)
      *why = 6;
    if (*why) break;
  }
  return rows;
}
