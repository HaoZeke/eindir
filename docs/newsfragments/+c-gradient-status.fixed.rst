``EindirObjectiveWrapper`` returns a gradient of NaN when the C gradient callback fails.
It ignored the status and returned whatever the callback had left in the buffer, which was zero for a callback that wrote nothing, so a driver took a failure for a stationary point.
