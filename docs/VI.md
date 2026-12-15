# Variational inference

Use `ohagi.vi` to opt in. Existing deterministic training, checkpoint and
deployment APIs retain their signatures. VI uses the base installation.

## Quick start with SVI

The high-level API follows the state-first workflow used by
[NumPyro SVI](https://num.pyro.ai/en/stable/svi.html). In OHAGI, the ELBO
binds the variational posterior and the objective callback. Neither a
probabilistic programming language nor global parameter state is needed.

```python
import jax
import jax.numpy as jnp
from ohagi import Adam
from ohagi.vi import Block, ELBO, Gaussian, SVI

posterior = Gaussian({"theta": jnp.array(0.0)}, (Block((0,)),))
batch = {"inputs": jnp.array([2.0, 3.0])}

def log_likelihood(params, batch):
    return -0.5 * (params["theta"] - batch["inputs"]) ** 2

elbo = ELBO.from_log_likelihood(posterior, log_likelihood, population=2,
                                analytic_kl=True)
svi = SVI(optim=Adam(0.03), loss=elbo, num_particles=16)
result = svi.run(jax.random.key(0), 300, batch)
print(result.losses[-1], svi.evaluate(result.state, batch))
```

`run` repeats one batch in a compiled scan. Use `svi.init(key)` and
`svi.update(state, batch)` for your own minibatch schedule. The update
returns the new `TrainState` and loss, with `update_with_metrics` providing
the detailed diagnostics. `evaluate` uses the saved RNG reproducibly
without changing the state. `get_params` returns the variational parameters,
not a sampled model. Resume a run with `init_state=result.state` and pass
`None` for the key if you want to continue the saved RNG stream.

By default each update generates fresh particles. For fixed-bank or weighted
VI, supply `vi_noise` and, if needed, `vi_weights` in the batch. The driver
uses the same optimizer, ELBO, state, and validity policy as `make_step`.
Use the `Draw` or `model_objective` adapters for stateful or projected models.
The [runnable Normal example](examples/vi_normal.py) recovers a known
analytic posterior using a fixed two-draw bank.

Prediction stays separate, as in [NumPyro's Predictive API](https://num.pyro.ai/en/stable/utilities.html#predictive).
For a composed OHAGI model, call
`Predictive(model, posterior, num_samples=100)(predict_key, result.state, new_batch)`.
The `observation` hook adds observation noise and the `feasibility` hook
reports original constraints per draw. Supply `noise=` if you want to reuse
an explicit evaluation bank. Certified host objectives and SciPy refinement
remain separate opt-in tools for custom optimization and line searches.

## Antithetic draws and NumPyro comparison

Supply antithetic base noise through the usual `vi_noise` batch field. Two
independent draws and their negatives give four model evaluations per update.

```python
eps = jax.random.normal(
    jax.random.key(42), (2, posterior.dimension), dtype=batch["inputs"].dtype
)
bank = jnp.concatenate((eps, -eps), axis=0)
state, loss = svi.update(result.state, {**batch, "vi_noise": bank})
```

Use a new key at each update for fresh pairs.

On a synthetic Bayesian neural network in float64 on CPU, OHAGI and NumPyro
received identical four-draw banks for 64 Adam updates at each of three
initializations. Their losses, gradients, and updated posterior parameters
agreed to within `8.9e-16` in absolute error.

A separate comparison ran 500 updates with four draws per update across eight
seeds. The table reports medians across seeds. Warm update time includes
gradient computation and the Adam update. The audit uses independent draws.

| Method | Warm ms/update | Audit negative ELBO | Held-out RMSE |
| --- | ---: | ---: | ---: |
| OHAGI, independent draws | 0.843 | 1.1820 | 0.5831 |
| OHAGI, antithetic draws | 0.839 | 1.1753 | 0.5651 |
| NumPyro, independent draws | 2.453 | 1.1761 | 0.5824 |

Antithetic draws improved the aggregate median RMSE. In the paired
comparison with independent OHAGI draws, RMSE improved on three of the
eight seeds, with a median paired change of +0.0020. This motivates
evaluating the sampling strategy on the target workload.

## Explicit draw-level API

Choose leaves by inspecting `jax.tree_util.tree_flatten_with_path(template)`.
A `Block((0,))` places a diagonal Gaussian over the first flattened leaf.
`Block((0, 2), full_covariance=True)` uses one joint Gaussian over those two
leaves, limited to 64 scalar coordinates. Use `train_remaining=True` to fit
the other floating leaves jointly. Otherwise they retain their template
values. A physical parameter with a transform must be initialized in latent
coordinates, for example the log of a positive affinity.

```python
import jax
import jax.numpy as jnp
from ohagi import Adam
from ohagi.vi import Block, Draw, ELBO, Gaussian, SampleBank, initialize, make_step

posterior = Gaussian({"affinity": jnp.array(0.0)}, (Block((0,), transform=jnp.exp),))

def objective(params, state, batch, key, training):
    residual = params["affinity"] * batch["inputs"] - batch["targets"]
    return Draw(-0.5 * residual**2, True, state, {})

adam = Adam(0.01)
state = initialize(posterior, adam, jax.random.PRNGKey(1))
bank = SampleBank(seed=2, size=16)
x = jnp.array([1.0, 2.0, 3.0])
batch = {"inputs": x, "targets": 2 * x,
         "vi_noise": bank.draws(posterior.dimension, x.dtype)}
elbo = ELBO(posterior, objective, population=len(x))
step = jax.jit(make_step(elbo, adam))
state, metrics = step(state, batch)
```

The objective must return a log likelihood (or the negative energy chosen
by the caller) per observation. For each draw, OHAGI averages the real rows
and adds `(log q - log p) / population` once, then averages over draws and
minimizes the result. Use a uniform minibatch for an unbiased estimate.
Padding is excluded from both row counts and eligibility checks. Supply
numerically safe values for padded inputs before model evaluation. Empty
batches, any ineligible real row in any draw, and nonfinite losses, gradients,
or candidate updates reject the entire update. The metrics report invalid
draw counts and update acceptance. The RNG advances on every attempt.
All draws see the same incoming nontrainable model state and separate
apply keys. On acceptance only the first draw's state is committed.
`vi_valid` already checks the reduced loss. The fitting code checks
derivatives and optimizer candidates separately before accepting an update.

The default prior is standard normal in latent coordinates. Set
`log_prior` for a different latent density. For a density in transformed
coordinates supply both `transform` and `log_abs_det`, the summed log
absolute Jacobian determinant of the transform at the latent point. The
transformed prior and Jacobian then enter the latent density. Transforms
must preserve the flattened block shape.

### Analytic KL and weighted draws

Set `analytic_kl=True` on `ELBO` to integrate supported prior terms exactly.
The default standard Normal and an explicit `NormalPrior(mean, scale)` are
both supported, including when the posterior block is full covariance.
The prior describes independent **latent** coordinates, with scalar or flat
vector mean and scale. A transform on the model inputs does not change that
latent prior. Custom `log_prior` callbacks, including transformed densities
with a Jacobian, continue to use the sampled log density ratio. The exact
contribution is added once per objective evaluation, with the same
population normalization as the sampled contribution. Without the flag, all
blocks use the original sampled estimator.

```python
from ohagi.vi import Block, ELBO, Gaussian, NormalPrior

posterior = Gaussian(
    initial_latent_parameters,
    (Block((0,), full_covariance=True, normal_prior=NormalPrior(0.0, 0.45)),),
)
elbo = ELBO(posterior, objective, population=len(x), analytic_kl=True)
batch = {**batch, "vi_noise": quadrature_nodes, "vi_weights": quadrature_weights}
```

Pass one finite, nonnegative weight per draw with positive total mass. The
weights are normalized internally and apply to the likelihood, any sampled
KL terms, and draw diagnostics. Zero weight is not an eligibility mask. All
draws are evaluated, and a failed draw still rejects the whole update.
`ELBO.evaluate` and `refine` also accept an explicit `draw_weights=` override.
Keep the same nodes and weights across a fixed-bank optimization stage and
restore them on resume. Predictive summaries assume ordinary posterior draws,
so use a separate random bank for those summaries.

## Fitting and prediction

Use `make_step` as the update in `EpochPlan`, attaching `vi_noise` to each
prepared batch. Draws from `SampleBank.grow` preserve all prior rows.
`draws(..., audit=True)` uses an independent stream. Use `refine` after Adam
to run SciPy L-BFGS with the same bank, RNG and model state across trials.
The default refinement evaluates in inference mode. Set `training=True`
to fix the objective in training mode instead.
It returns parameters and the SciPy status. Initialize new Adam moments if
restarting Adam from the refined parameters. For exact minibatch resume,
the caller must also restore the data order or use a fixed order.

Use `ohagi.vi.checkpoint.save(path, state, bank)` and `load(path)` to
checkpoint the posterior arrays, Adam moments, model state, PRNG and bank
seed/size. Recreate the same layout, priors, transforms and objective on
reload. The checkpoint uses the existing numeric PyTree format.

`sample_parameters` returns transformed parameter draws. Use `sample_latent`
and summarize its blocks for posterior intervals in the untransformed coordinates.
`predict` returns a draw axis on the existing model outputs. Supply
`feasibility(outputs, batch)` to check original constraints per draw, and
`observation(outputs, key)` to generate observation noise for each draw.
Use `summary` separately on the latent prediction (for example
`result["outputs"]["projected"]`) and on `result["observations"]`.
The reported SD and equal-tail interval refer to the chosen samples.
Passing targets and a mask reports elementwise held-out interval coverage
and mean width. Infeasible predictions remain visible to the caller.

## Save and load a posterior

KKT-HardNet and NLPOptNet add the posterior to the saved model bundle when
training runs with VI enabled. To add a posterior fitted separately, or to
export a DAE trainer's posterior, use:

```python
from ohagi.serialization import load_vi

fit.save("run/metadata.json", example_input=X_train[:1])
posterior = load_vi("run/metadata.json")
draws = posterior.predict(X_new[:1], num_samples=100, seed=42)
```

Use `context=p_train[:1]` at export and `context=p_new[:1]` at prediction
for a DAE with known row-wise physical parameters. An inferred physical
parameter is already part of the posterior. The portable JAX graph has the
input and context shapes used for export, typically one row, and accepts
different numbers of posterior draws. It returns model outputs, with named
solver diagnostics represented as dictionaries. Caller-defined observation
noise and feasibility callbacks are not part of the portable graph.

For bundles that also include deterministic inference, `ohagi.inference.load`
returns the usual predictor and exposes the posterior on `model.vi`.
`model.predict` is unchanged, and `model.vi` is `None` for older bundles
without VI. OHAGI's `save_model(..., vi=fit)` adds a context-free posterior
using the ordinary inference signature. Keep the bundle directory together
when moving or copying it.

The pickle-free checkpoint includes Gaussian means, log scales and
full-covariance factors, jointly fitted deterministic leaves, model state,
optimizer state, RNG, and step. The loaded posterior exposes the numeric
state as `posterior.state`. Resuming optimization still requires the
original posterior layout and objective. The portable prediction graph does
not need those Python callables or the frontend package at load time.

## Frontend opt-in

On the matching frontend checkouts, turn on VI with
`model.model(vi=True)["vi"]` in KKT-HardNet,
`model.optimize(vi=True)["vi"]` in NLPOptNet, or
`trainer.fit(..., vi=True).vi` in DAE-HardNet. A `vi` mapping in the
frontend configuration enables VI and supplies default options. An explicit
mapping overrides those options, and `vi=False` disables VI for that call.
Each frontend uses the deterministic weights as initialization and fits the
posterior on the training split. The standalone `fit_vi` methods skip the
deterministic stage when weights are already available.
All paths return the same `VIFit` type. Call `fit.predict(X_new)` for posterior
predictions or `fit.sample_parameters()` for model-parameter draws.

The convenience path defaults to 300 Adam steps, four fresh draws per
step, seed 0, and diagonal Normal uncertainty over floating parameters.
Use `blocks=` to select leaves. With observed targets, the default
likelihood uses a Gaussian unit observation scale. Override it with
`noise_scale=` or provide a custom `log_likelihood=`. The convenience path
fits the supplied data as one batch. Use `SVI.update` for minibatch control
and the certified host interface for specialized projection acceleration.

All three use the same VI transition above.

- KKT-HardNet. Pass its shared projected composition to
  `model_objective(projected_model, row_log_likelihood)`. The likelihood
  can use `outputs["projected"]` for observed state values and return
  regression or constraint metrics in its second return value.
- DAE-HardNet. Wrap the DAE reconstruction and residual evaluation in a
  `Draw` callback when derivatives or inverse parameters are needed. For
  example, use `log_data_density - physics_weight * row_residual_squared`
  as the per-row value and the projection gradient-eligibility mask as
  `eligible`. Put the physical parameters in the template alongside weights
  and select only the physical leaves if the network should remain frozen.
- NLPOptNet. Pass its projected composition to `model_objective`, or use a
  `Draw` callback around its stateful objective. For an unsupervised
  energy-based objective, return the negative per-instance task energy and
  report it separately from the VI density ratio. Call the same step from
  its shared epoch engine. Flax parameters may be supplied as PyTrees.

Given the frontend's composed model and initialized parameters, the same
`Gaussian`, `initialize` and `make_step` calls apply. For example, the two
projected-model adapters differ only in how they supply the row objective:

```python
def kkt_likelihood(outputs, batch):
    error = outputs["projected"] - batch["targets"]
    return -0.5 * (error**2).sum(axis=-1), {"mse": (error**2).mean()}

kkt_draw = model_objective(kkt_projected_model, kkt_likelihood)

def nlp_likelihood(outputs, batch):
    energy = task_energy(batch["theta"], outputs["projected"])
    return -energy, {"task_energy": energy.mean()}

nlp_draw = model_objective(nlp_projected_model, nlp_likelihood)
```

For DAE-HardNet, `dae_model` is the projected DAE composition exposed as
`DAETrainer.model`. Its input parameter template can be a dict containing
the backbone `weights` and the latent physical parameters. Select the
physical-parameter leaf and set `train_remaining=True` to train the weights
jointly, or leave it false to freeze them. The `physics` value below has
already been transformed by `Gaussian`.

```python
def dae_draw(params, state, batch, key, training):
    shape = batch["inputs"].shape[:1] + params["physics"].shape
    decoded, info, _, _ = dae_model.forward(
        params["weights"], batch["inputs"],
        jnp.broadcast_to(params["physics"], shape),
    )
    error = decoded["states"] - batch["targets"]
    return Draw(-0.5 * (error**2).sum(axis=-1),
                info.gradient_eligible, state, {"mse": (error**2).mean()})
```

For any frontend, run the existing engine with the VI step and its
prepared batches:

```python
from ohagi.training.engine import Engine, EpochPlan

result = Engine.execute(EpochPlan(state, [batch], step=step))
state = result.state
```

Runnable frontend examples are in `.github/scripts/vi_frontend_examples.py`.
Run it with `kkt`, `dae`, or `nlp` in an environment with the corresponding
frontend installed. The downstream packages are not required by OHAGI VI.

## Projection and simultaneous solves

### Certified host projection

Use `ohagi.vi.certified.CertifiedProjection` when the application or solver
provides a projector, a certificate for its predicted state, and an adjoint
at the final solution. This is an opt-in **host** path and is not called by
the standard JIT training step. It works with any projection geometry that
can supply those operations. The provider retains ownership of numerical
solves, KKT certification, and the local implicit derivative.

`FixedBlockSolver` compacts uncertified rows into fixed JIT batches. Certified
rows skip the iterative solve. Rejected starts go through a correcting solve
and a cold retry if needed. A cold failure rejects the objective evaluation.
The certificate must establish the appropriate KKT and derivative branch,
including activity and regularity conditions where needed. Checking primal
feasibility alone is not enough to reuse the KKT derivative. The provider's
adjoint is evaluated at the verified solution and never differentiates the
initial guess or predicts the gradient itself from the cache.

```python
from ohagi.vi.certified import CertifiedProjection, make_host_objective

adapter = CertifiedProjection(solve=solve_rows, adjoint=solution_adjoint,
                              predict=certified_candidate)
score = make_host_objective(adapter, propose, negative_data_term,
                            normalized_kl, primal=extract_primal)
value, gradient, trial, work = score(params, fixed_noise, identity=batch_and_bank_id)
snapshot = adapter.accept(trial)  # Only after the optimizer accepts the trial.
value, gradient, trial, work = score(
    next_params, fixed_noise, identity=batch_and_bank_id,
    previous=snapshot, mode="predictor",
)
```

`propose` returns draw-major raw targets, contexts, and variational draws.
The normalized negative data term can include observations, physics, or
both. Preserve an analytic KL by supplying it explicitly, or use a
regularizer that closes over the fixed bank. Keep the
noise fixed across all line-search trials. Each call returns a trial, not
an accepted snapshot. Reuse requires fixed input order and a stable bank
prefix. Change the identity if input content or ordering, projection/model
configuration, or the bank mapping changes. With unknown identity, the
adapter uses the cold path. New prefix entries may use spatial nearest
neighbors in draw coordinates. The snapshot holds at most `max_cache_rows`
and the fast path does not require a dense matrix over all sample pairs.

For weighted host objectives, pass `per_draw=True` to `make_host_objective`
and return one already population-normalized negative data term per draw.
Pass `draw_weights=` to the scorer. Use `posterior.analytic_kl(params) / N`
in the regularizer when all priors are supported. With mixed priors, also
include the weighted sampled ratios from
`posterior.realize(params, eps, analytic_kl=True)` so the custom-prior
contribution is not lost.

### Multiplier-only differentiable adapter

`ohagi.vi.reuse` provides a host-side accepted-iterate cache and a
differentiable multiplier-start adapter for backends with public
`project_training`. Use a model/geometry/bank-mapping fingerprint as the
scope and an input-content fingerprint and stable bank row ID as the key.
Without stable identities pass no start. Read during trials and publish
only after outer acceptance and KKT checks. A caller with a sensitivity or
active-set predictor can supply a predictor that returns multiplier
starts. `ProjectionCache.nearest` can find a retained draw when the caller
supplies a host distance that rules out incompatible inputs. The adapter
corrects through the backend and retries cold on a
failed certificate. The caller rejects a failed final certificate. The
cache is deliberately outside checkpoints and may be rebuilt cold.
Use `kkt_certificate` to combine primal, dual, complementarity, and
stationarity residuals computed for the original projection problem.
The certificate probe is nondifferentiable. The selected correction is
then solved again for the pullback. It reuses the passed certificate for
the identical warm solve. A cold fallback gets its own check. This can
still cost more than a cold solve.

A full primal–dual training start requires a public differentiable backend
method with distinct projection target and initial primal-dual iterate,
with zero cotangents for the initializer and a pullback evaluated at the
verified solution. The current adapter uses only public multiplier starts.

### Simultaneous SAA

`ohagi.vi.structured.schur_step` eliminates independent local blocks in
an arrowhead system assembled by the caller. The caller supplies shared
and local KKT blocks and owns globalization and branch selection. This is
independent of the VI optimizer. `schur_batched` uses stacked factorization
and vectorized reduction when local dimensions match. Use `schur_step`
when blocks have mixed sizes. Only use a feasibility-only implicit
formulation when the local equations uniquely specify the intended state
on the chosen branch. Underdetermined projections require the inner
projection optimality conditions.
