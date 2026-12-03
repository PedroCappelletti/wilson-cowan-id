---
type: note
status: inbox
project: "[[Investigación Neurociencia]]"
fecha: 2026-10-28
tags: [wilson-cowan, gray-box, arquitectura, control]
pdf: "[[arquitectura-modelos-graybox.pdf]]"
---

# Arquitectura de los modelos gray-box de Wilson-Cowan

## 1. Planta, datos y notación

Los modelos se ajustan sobre trayectorias simuladas. El estado observado es $x = (I, E)^\top$, las actividades de las poblaciones inhibitoria y excitatoria. La entrada es $u = (P, Q)^\top$, el comando de luz sobre la población excitatoria ($P$) y sobre la inhibitoria ($Q$). La salida del modelo es la trayectoria completa de $x$; el ajuste no se hace contra el LFP.

Cada escenario dura 2 s, muestreado con $\Delta t = 0{,}5$ ms (4001 muestras), con el estímulo encendido entre 100 y 1900 ms. Las plantas son Wilson-Cowan con los parámetros verdaderos más un mecanismo que el modelo no tiene:

- **Refractariedad:** la sigmoidea se multiplica por $(1 - r\,x)$, con $r = 0{,}10$.
- **Actuador:** a las poblaciones no llega $P$ sino $P_{ef} = \min\big(3, \max(-3, P_{lag})\big)$, con $\dot P_{lag} = (P - P_{lag})/\tau$ y $\tau = 1$ ms, y lo mismo para $Q$. Esta saturación dura (recorte) es simétrica porque el comando del controlador del paper es libre de signo.

El comando se mantiene constante entre muestras, tanto en la planta como en el modelo. La planta se integra con RK4 a 0,05 ms, con 10 subpasos por muestra (`scripts/gen_uncertain_dataset.py`, `generar_con`). A $I$ y $E$ se les suma ruido blanco gaussiano independiente, con σ por muestra de 0,0032 y 0,016. En el resto del documento esos niveles se nombran σ = 0,01 y σ = 0,05, su equivalente a 20 kHz: el σ se escala por $\sqrt{2/20}$ para que la densidad espectral del ruido sea la misma que con muestreo de 20 kHz (`scripts/esc_gen_ruido.py`, opción `--ref-fs`).

Los estímulos son de seis familias: tren cuadrado, APRBS, theta-gamma, Poisson, chirp y ruido blanco filtrado a 50, 150 o 400 Hz (`scripts/esc_gen_amplitud.py`). Cada escenario tiene una amplitud $A$ y el comando es bipolar: $P \in [-A, A]$ y $Q \in [-A_Q, A_Q]$, con $A_Q = \tfrac{14}{12}A$ porque el controlador pide más en $Q$ que en $P$. Hay 72 escenarios de entrenamiento, uno por familia y por amplitud entera de 1 a 12. Validación y test tienen 12 escenarios cada uno, con amplitudes fuera de esa grilla (de 1,5 a 11,5). El test suma además los 14 escenarios de test del conjunto anterior, de amplitud chica. Con $A$ hasta 12, el entrenamiento cubre el rango de comandos que pide el controlador ($P$ entre −13 y 13). Los valores identificados que se citan son de esa tanda (`e25`).

## 2. Backbone

Todos los modelos comparten el campo de Wilson-Cowan reducido,

$$
f_{WC}(x, u; \beta) =
\begin{bmatrix}
\tfrac{1}{\tau_i}\big(-I + \sigma(a_i u_i) - k_i\big)\\[3pt]
\tfrac{1}{\tau_e}\big(-E + \sigma(a_e u_e) - k_e\big)
\end{bmatrix},\qquad
\begin{aligned}
u_i &= w_{IE}E - w_{II}I + Q - \theta_i\\
u_e &= w_{EE}E - w_{EI}I + P - \theta_e
\end{aligned}
\tag{1}
$$

con $\sigma(z) = 1/(1 + e^{-z})$ y $\beta = (w_{EE}, w_{EI}, w_{IE}, w_{II}, \tau_e, \tau_i, a_e, a_i, \theta_e, \theta_i)$.

Los diez parámetros se guardan como variables libres $\tilde\beta$ y se transforman con $\beta = \mathrm{softplus}(\tilde\beta)$, para que sean siempre positivos. Los offsets no son libres: se recalculan en cada evaluación como $k_e = \sigma(-a_e\theta_e)$ y $k_i = \sigma(-a_i\theta_i)$, de modo que $x = 0$ con $u = 0$ sigue siendo un equilibrio cuando cambian $a$ y $\theta$.

$P$ y $Q$ entran sumados al argumento de cada sigmoidea, y en ningún otro lugar. Esa es la estructura que usa el despeje del controlador de Martínez et al. (2022, ec. 6).

Código: `GrayBoxWC.backbone(x, P, Q)`, en `src/neural_ode/dynamics.py`. Devuelve $(\dot I, \dot E)$ en ese orden; la convención del estado en todo el código es `x[..., 0] = I`, `x[..., 1] = E`.

## 3. Modelo completo y discretización

Los modelos con corrección son aditivos:

$$
\dot x = f_{WC}(x, u; \beta) + \mathcal{N}_\phi(\xi) \tag{2}
$$

donde $\xi$ es la entrada de la corrección, que cambia según la variante (sección 4), y $\mathcal{N}_\phi$ devuelve una componente para $I$ y otra para $E$. Sin corrección, $\mathcal{N}_\phi \equiv 0$ y el modelo es el white-box.

El modelo se integra con RK4 de paso fijo $\Delta t$, con el comando retenido durante el paso:

$$
x_{k+1} = x_k + \tfrac{\Delta t}{6}\,(k_1 + 2k_2 + 2k_3 + k_4),\qquad
k_1 = F(x_k, u_k),\ \ k_2 = F\big(x_k + \tfrac{\Delta t}{2}k_1, u_k\big),\ \dots \tag{3}
$$

con $F$ el lado derecho de (2). Código: `rk4_step` y `rollout`, en `src/neural_ode/integrate.py`. `rollout(f, x0, P_seq, Q_seq, dt)` recibe el estado inicial y la secuencia completa del comando, y devuelve la trayectoria de $T+1$ puntos.

Las variantes con historia reciben en cada paso un vector con el comando actual y los retardos, no un escalar. El backbone toma siempre el canal 0, que es el comando actual.

## 4. Correcciones con red neuronal

Todas las correcciones con red son agnósticas a la física (puramente basadas en datos) y se distinguen por su memoria del comando. En las tres variantes, $\mathcal{N}_\phi$ es un perceptrón de dos capas ocultas de 32 unidades con tangente hiperbólica:

$$
\mathcal{N}_\phi(\xi) = W_3\,\tanh\!\big(W_2 \tanh(W_1 \xi + b_1) + b_2\big) + b_3,\qquad W_3 \in \mathbb{R}^{2\times 32} \tag{4}
$$

Los sesgos y $W_3$ arrancan en cero, así que al inicio del entrenamiento $\mathcal{N}_\phi = 0$ y el modelo coincide con el backbone. Las variantes cambian solo $\xi$. Se elige con el argumento `correction_inputs` de `GrayBoxWC`; la red está en `GrayBoxWC.g` y se evalúa con `GrayBoxWC.g_out`.

### 4.1 Corrección sin memoria: $\xi = (I, E)$

$\xi \in \mathbb{R}^2$ (variante `B`, `correction_inputs="x"`). La corrección depende solo del estado actual: no ve el comando ni el pasado. Tiene 1218 pesos, más los 10 de β.

Como $\mathcal{N}_\phi$ no depende de $u$, (2) sigue siendo afín en $u$ dentro de cada sigmoidea, y la inversión del modelo en forma cerrada que hace el controlador sigue valiendo: alcanza con restar $\tau\,\mathcal{N}_\phi(x)$ del objetivo antes de invertir la sigmoidea.

### 4.2 Historia del comando: $\xi = (I, E, P_k, \dots, P_{k-K+1}, Q_k, \dots, Q_{k-K+1})$

$\xi \in \mathbb{R}^{2+2K}$ (variante `H`, `correction_inputs="xhist"`). La red ve el comando actual y los $K - 1$ anteriores de cada canal, a paso $\Delta t$:

- con $K = 10$ (5 ms de memoria), 1858 pesos;
- con $K = 40$ (20 ms), 3778.

La historia se arma con `apilar_historia` (`src/neural_ode/graybox_train.py`), con ceros antes del inicio de la trayectoria. El orden de cada canal es $[u_k, u_{k-1}, \dots]$.

El comando actual $u_k$ entra dos veces: en el argumento de la sigmoidea, por (1), y en la red, por (4). El modelo deja de ser afín en $u_k$.

### 4.3 Banco de filtros FIR: $\xi = (I, E, z)$, con $z = A\,h_k$

$h_k = (P_k, \dots, P_{k-K+1}, Q_k, \dots, Q_{k-K+1}) \in \mathbb{R}^{2K}$ es la misma historia de 4.2. Una capa lineal sin sesgo la resume en $n$ canales:

$$
z = A\,h_k,\qquad A \in \mathbb{R}^{n\times 2K},\qquad \xi = (I, E, z) \in \mathbb{R}^{2+n} \tag{5}
$$

Es la variante `K`, con `correction_inputs="xconv"` y `n_fir` $= n$. Cada fila de $A$ es un filtro FIR sobre la historia de los dos comandos. $A$ y la red se entrenan juntas, sin forma impuesta. Con $K = 40$, se probaron $n$ = 4, 8 y 16: 1666, 2114 y 3010 pesos.

Código: `_FIRMLP` en `src/neural_ode/dynamics.py`. `_FIRMLP.fir` es $A$ y `_FIRMLP.mlp` es (4).

$z$ es lineal en $u_k$, pero la red no, así que como en 4.2 el comando actual entra en la sigmoidea y en la red. El rango efectivo de $A$ queda bajo. Con los datos de 200 ms (muestreo de 20 kHz y $K = 400$), su dimensión efectiva fue de 2,7 con $n = 4$ y 3,9 con $n = 8$, y muestras vecinas del comando tenían correlación 0,990. La forma de cada fila de $A$ no se puede leer como un núcleo físico.

## 5. Backbone expandido (sin red)

### 5.1 Backbone expandido refractario

Variante `S` (`structured=True`). Se agregan tres parámetros al backbone:

$$
\dot x_j = \tfrac{1}{\tau_j}\Big(-x_j + (1 - r_j\,x_j)\,\sigma(a_j u_j) - k_j\Big),\qquad
P \to \frac{\tanh(\alpha P)}{\alpha},\quad Q \to \frac{\tanh(\alpha Q)}{\alpha} \tag{6}
$$

con $r_j \in [0, 2]$ y $\alpha \in [10^{-3}, 10]$ acotados por recorte, sin softplus, para que el gradiente no se anule cerca de cero. $\alpha \to 0$ es el canal lineal. Son 13 parámetros. Con $r$ arrancando cerca de 0, $r_j$ queda trabado en el borde y el modelo colapsa al white-box; por eso se entrena arrancando del β del white-box y con $r_j = 0{,}05$.

En la planta con refractariedad, el modelo con σ = 0,01 identificó $r_E = r_I = 0{,}102$ (verdadero 0,10) y $\alpha$ en la cota inferior, que es lo correcto, porque esa planta no satura. El error medio de $\hat\beta$ es de 0,24 % con σ = 0,01 y de 0,49 % con σ = 0,05 (media de tres semillas).

La inversión del modelo sigue siendo en forma cerrada: se divide el objetivo por $(1 - r_j x_j)$ y se invierte la saturación con artanh. Ya está implementado en `IMCController` (argumento `structured`).

### 5.2 Backbone expandido con actuador

`LagGrayBox`, en `src/neural_ode/memory.py`. El estado se aumenta con una copia del filtro del actuador:

$$
y = (I, E, \hat P, \hat Q)^\top,\qquad
\dot{\hat P} = \frac{P - \hat P}{\hat\tau},\quad
\dot{\hat Q} = \frac{Q - \hat Q}{\hat\tau},\quad
\dot x = f_{WC}\big(x,\ s(\hat P),\ s(\hat Q);\ \beta\big),\quad s(v) = \min\!\big(\tfrac{1}{\alpha}, \max(-\tfrac{1}{\alpha}, v)\big) \tag{7}
$$

Son 12 parámetros: β, $\hat\tau = \mathrm{softplus}(\tilde\tau) + \tau_{min}$ y $\alpha$, cuya inversa $1/\alpha$ es el nivel de saturación. Con `recorte=False`, $s(v) = \tanh(\alpha v)/\alpha$, la forma de la saturación suave (tanh) $3\tanh(u/3)$ de la línea anterior. El piso es $\tau_{min} = \max(0{,}15;\ 0{,}6\,\Delta t) = 0{,}3$ ms, porque con $\Delta t = 0{,}5$ ms y $\hat\tau < 0{,}18$ ms el RK4 se vuelve inestable.

$\hat P$ no se observa. Al inicio de cada ventana de entrenamiento se calcula exacto recorriendo el filtro sobre todo el comando, con la solución del retenedor de orden cero:

$$
\hat P_{k+1} = a\,\hat P_k + (1 - a)\,P_k,\qquad a = e^{-\Delta t/\hat\tau}
$$

Código: `LagGrayBox.filtered_inputs`. Sin esto, arrancar cada ventana con $\hat P = P$ metía un transitorio falso que sesgaba $\hat\tau$ a la mitad.

En la planta con actuador, el modelo con warm start, que es el que se usa en el control, identificó $\hat\tau$ entre 0,993 y 0,999 ms (verdadero 1,0 ms) y el nivel de saturación $1/\hat\alpha$ entre 2,99 y 3,00 (verdadero 3), en las tres semillas y los dos niveles de ruido. El error medio de $\hat\beta$ es de 0,10 % con σ = 0,01 y de 0,72 % con σ = 0,05. El nivel se identifica porque los comandos de entrenamiento pasan de ±3 y la saturación dura actúa sobre los datos. Con estímulos en $[0, 2]$ la saturación dura no actuaba, $\alpha$ no recibía gradiente y el nivel quedaba en su valor inicial, 10.

Para el control, $u$ llega a $x$ solo a través de $\hat u$: el grado relativo de $P$ a $E$ es 2, y la inversión del modelo en forma cerrada del paper deja de valer. Con ese controlador, de este modelo se usa solo β.

### 5.3 Latent ODE

`LatentGrayBox` (`src/neural_ode/memory.py`) agrega un estado $z \in \mathbb{R}^2$ sin forma física: $\dot z = h_\psi(I, E, z, P, Q)$ y $\dot x = f_{WC}(x, u) + \mathcal{N}_\phi(I, E, z)$, con $z = 0$ al inicio de cada ventana. Se probó en el escalado sin ruido, con la planta con actuador y los datos de 200 ms, y dio $R^2 = -0{,}51$ contra el término faltante. No está en las tandas actuales.

## 6. Cómo se obtienen los parámetros

`scripts/esc_run.py` entrena una configuración. Con datos de 2 s:

1. **Ventanas.** Las trayectorias de entrenamiento (72 escenarios) se parten en ventanas de $W = 10$ muestras (5 ms), o de 40 (20 ms) en los entrenamientos `B400`. Cada una arranca del estado observado (`make_windows`).
2. **Pérdida.** El error cuadrático medio entre la trayectoria predicha por (3) y la observada, sobre todas las ventanas.
3. **Optimización.** Adam durante 1500 épocas, con tasas de 0,05 para los pesos, 0,02 para los demás parámetros físicos y 0,003 para la red, y el gradiente recortado en 10. Después, L-BFGS solo sobre los parámetros físicos.
4. **Selección.** Cada 100 épocas y una vez más después del L-BFGS, el modelo se integra libre sobre los 12 escenarios de validación, y se guarda el estado con menor NRMSE (`MejorVal`). No se usa el test para elegir nada.
5. **Arranque.** Ignorante, con los diez parámetros en 1,0, o desde el β de un white-box ajustado sobre los mismos datos (`--init-params`).

Funciones: `fit` y `TrainConfig` en `src/neural_ode/graybox_train.py`; `fit_aug` y `AugTrainConfig` en `src/neural_ode/memory.py` para el backbone expandido con actuador y la latent ODE, que siguen el mismo esquema sin el paso de L-BFGS.

## 7. Cuadro comparativo

| | white-box | corrección sin memoria | historia | banco de filtros FIR | backbone expandido refractario | backbone expandido con actuador |
|----------------|---------|---------|-----------|-----------|-----------|-----------|
| variante en el código | `whitebox` | `B` | `H` | `K` | `S` | `lag` |
| estado | $(I, E)$ | $(I, E)$ | $(I, E)$ | $(I, E)$ | $(I, E)$ | $(I, E, \hat P, \hat Q)$ |
| entrada de la corrección | no tiene | $I, E$ | $I, E, h_k$ | $I, E, A h_k$ | no tiene | no tiene |
| dónde entra $u_k$ | sigmoidea | sigmoidea | sigmoidea y red | sigmoidea y red | sigmoidea, tras saturación | a través de $\hat u$ |
| memoria del comando | no | no | $K$ muestras | $K$ muestras | no | un polo, $\hat\tau$ |
| afín en $u_k$ dentro de la sigmoidea | sí | sí | no | no | sí, tras invertir la saturación | no; grado relativo 2 |
| parámetros | 10 | 1228 | 1868 ($K$ = 10) | 2124 ($n$ = 8) | 13 | 12 |
| inversión del modelo en forma cerrada (ec. 6 del paper) | sí | sí, restando $\mathcal{N}_\phi$ | no | no | sí | no |
| qué necesita guardar el controlador | nada | nada | los $K - 1$ comandos anteriores | los $K - 1$ comandos anteriores | nada | $\hat P, \hat Q$ |

## 8. Consecuencias para el diseño del controlador

> **Prueba previa, no vigente.** Esta sección trata el modelo identificado usado dentro del controlador. Fue una prueba y no es la línea actual del proyecto. Lo vigente es el controlador del paper tal cual, con los parámetros del paper, y el modelo identificado conectado al controlador en lugar de la planta, al lado del simulador: `controlador_planta_modelo.pdf`.

**Evaluación del modelo dentro del controlador.** Todos los modelos son módulos de PyTorch con firma `modelo(x, P, Q) → ẋ` (en el backbone expandido con actuador, `x` incluye $\hat P$ y $\hat Q$), así que $\partial \dot x / \partial u_k$ se obtiene por diferenciación automática. Un checkpoint se carga con `cargar(ruta)`, en `scripts/esc_eval.py`, que reconstruye la variante a partir de los flags guardados y devuelve el modelo y el checkpoint.

**Invertibilidad.** El controlador del paper fija un $\dot x$ objetivo y despeja el comando que lo produce. En el backbone, $u_k$ entra sumado al argumento de una sigmoidea monótona, y la inversión del modelo es en forma cerrada (ec. 6 del paper). En la corrección sin memoria también, porque $g(I, E)$ no depende del comando y solo desplaza el objetivo. Con historia y banco de filtros FIR, $u_k$ entra además a la red, junto con los comandos anteriores. Despejarlo requiere resolver en cada paso una ecuación no lineal en $(P_k, Q_k)$, sin fórmula cerrada. Esa ecuación puede tener varias soluciones o ninguna: el entrenamiento no obliga a la red a ser monótona en $u_k$, y fuera del rango de los estímulos de entrenamiento ($|P| \le 12$, $|Q| \le 14$) la red no tiene datos que la restrinjan. Un controlador que use estos modelos sin invertirlos (MPC, o la estructura IMC clásica con el modelo completo en paralelo) evita ese problema.
**Valores identificados** con σ = 0,01, semilla 0, para quien quiera usar los parámetros directamente:

| | $w_{EE}$ | $w_{EI}$ | $w_{IE}$ | $w_{II}$ | $\tau_e$ | $\tau_i$ | $a_e$ | $a_i$ | $\theta_e$ | $\theta_i$ |
|------------------------|----|----|----|----|----|----|----|----|----|----|
| verdaderos | 6,40 | 4,80 | 6,00 | 1,20 | 1,00 | 2,00 | 1,20 | 1,00 | 2,80 | 4,00 |
| refractariedad, white-box | 5,98 | 4,69 | 5,78 | 1,65 | 1,04 | 2,07 | 1,05 | 0,89 | 2,70 | 3,84 |
| refractariedad, corrección sin memoria con warm start | 6,39 | 4,79 | 5,99 | 1,26 | 1,04 | 2,08 | 1,20 | 1,01 | 2,77 | 3,95 |
| refractariedad, backbone expandido | 6,41 | 4,79 | 6,00 | 1,21 | 0,99 | 1,99 | 1,20 | 1,00 | 2,81 | 4,00 |
| actuador, white-box | 10,82 | 9,18 | 16,21 | 7,59 | 1,70 | 3,03 | 0,76 | 0,34 | 3,39 | 8,49 |
| actuador, historia con comando actual, warm start | 12,60 | 9,72 | 18,37 | 2,17 | 1,64 | 2,60 | 0,49 | 0,19 | 4,28 | 12,10 |
| actuador, backbone expandido con warm start | 6,39 | 4,79 | 5,99 | 1,20 | 1,00 | 2,00 | 1,20 | 1,00 | 2,80 | 4,00 |

En el actuador, el white-box y las redes compensan la saturación dura deformando $\hat\beta$: el error medio es de 122 % en el white-box y de 98 % en la historia con comando actual (σ = 0,01, semilla 0). El backbone expandido representa la saturación dura y queda en 0,11 %.

## 9. Archivos y funciones

| archivo | qué contiene |
|----------|-------------|
| `src/neural_ode/dynamics.py` | `GrayBoxWC` (backbone, red, backbone expandido refractario), `_FIRMLP` (banco de filtros FIR) |
| `src/neural_ode/memory.py` | `LagGrayBox` (backbone expandido con actuador), `LatentGrayBox`, `fit_aug` |
| `src/neural_ode/integrate.py` | `rk4_step`, `rollout` |
| `src/neural_ode/graybox_train.py` | `TrainConfig`, `VARIANTS`, `build_model`, `make_windows`, `apilar_historia`, `fit`, `MejorVal`, `load_split` |
| `src/neural_ode/closed_loop.py` | `IMCController` (el controlador del paper), plantas para lazo cerrado |
| `src/neural_ode/closed_loop_ext.py` | `simulate_closed_loop_ext` (simulación del lazo cerrado), `theta_gamma_ventana_refs` (referencia theta-gamma) |
| `src/wilson_cowan/model.py`, `uncertainty.py` | la planta, los estímulos y las perturbaciones |
| `scripts/esc_run.py` | entrena una configuración y guarda el JSON y el checkpoint |
| `scripts/esc_eval.py` | `cargar` (reconstruye un modelo desde su checkpoint), métricas |
