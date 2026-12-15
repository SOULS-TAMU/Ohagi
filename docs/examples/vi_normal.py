"""Estimate a Gaussian location with the public SVI facade."""

import jax
import jax.numpy as jnp
import numpy as np

from ohagi import Adam
from ohagi.vi import Block, ELBO, Gaussian, SVI


def main():
    posterior = Gaussian({"theta": jnp.array(0.0)}, (Block((0,)),))

    def log_likelihood(params, batch):
        return -0.5 * (params["theta"] - batch["inputs"]) ** 2

    elbo = ELBO.from_log_likelihood(
        posterior, log_likelihood, population=2, analytic_kl=True
    )
    svi = SVI(optim=Adam(0.03), loss=elbo)
    batch = {
        "inputs": jnp.array([2.0, 3.0]),
        # Fixed, moment-matched draws make the quadratic toy objective exact.
        # Remove vi_noise to use fresh Monte Carlo particles at every step.
        "vi_noise": jnp.array([[-1.0], [1.0]]),
    }
    fitted = svi.run(jax.random.key(0), 300, batch)
    mean, log_sd, _ = fitted.params["gaussian"][0]
    estimate = [float(mean[0]), float(jnp.exp(log_sd[0]))]
    np.testing.assert_allclose(estimate, [5 / 3, 1 / np.sqrt(3)], atol=1e-4)
    print(f"Posterior mean: {estimate[0]:.4f}, SD: {estimate[1]:.4f}")


if __name__ == "__main__":
    main()
