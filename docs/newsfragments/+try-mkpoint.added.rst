``Bounds::try_mkpoint`` draws the same point as ``Bounds::mkpoint`` and returns ``Error::OutOfBounds`` where that one panics: at a bound that is not finite, and at a width that overflows.
The message names the coordinate, and so does the message of the panic.
