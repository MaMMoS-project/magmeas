"""Utility classses and functions called within magmas. Not intended for use."""

import mammos_entity as me
import mammos_units as u
import numpy as np


def rextract(superstr, startsub, endsub):
    """
    Extract a substring from a string in reverse order.
    This means the substring between the first occurrence of endsub and from
    there the last occurence of startsub not including either of those two
    will be returned. For example:
        rextract('The quick brown fox', 'quick ', ' fox') will return 'brown'.

    Parameters
    ----------
    superstr : STR
        String from which the substring is to be extracted from.
    startsub : STR
        Substring of superstr after which the substring to be extracted starts.
    endsub : STR
        Substring of superstr before which the substring to be extracted ends.

    Returns
    -------
    STR
        Substring that gets extracted from string.

    """
    endind = superstr.index(endsub)  # starting index
    startind = superstr.rindex(startsub, 0, endind)  # endindex
    return superstr[startind + len(startsub) : endind]


def _process_plot_args(sweep, arg):
    """Doe some internal processing to return the values to plot."""
    if isinstance(arg, me.Entity | u.Quantity | np.ndarray | list):
        return arg
    elif isinstance(arg, str):
        if arg in sweep:
            return sweep[arg]
        else:
            arg_key = sweep.get_entity_key(arg)
            if arg_key is None:
                raise AttributeError(
                    f"The given argument was of type string and contained '{arg}'. "
                    + "This could neither be found as a key, nor as an "
                    + "ontology_label. Please check, if the argument was correct."
                )
            elif isinstance(arg_key, list):
                raise AttributeError(
                    f"The ontology_label '{arg}' was found more than once in "
                    + f"the given magmeas object under the keys {arg_key}. "
                    + "Please resolve this ambiguity and try again."
                )
            else:
                return sweep[arg_key]
    else:
        raise TypeError(
            f"The given argument was of type {type(arg)} which is not supported. "
            + "Please only pass keys as strings or objects of type Entity, "
            + "Quantity, ndarray or list to this function."
        )


def _process_calc_args(
    sweep, required_labels, conditions=None, conversions=None, *args, **kwargs
):
    """Prepare data used for a calculation.

    Parameters
    ----------
    sweep: SWEEP-like
        The Sweep-like object for which the needed entity is going to be
        extracted.
    requirements: TUPLE[STR | TUPLE]
        A tuple of the ontology labels for which entities are looked up in sweep.
        Can also contain another tuple, which then can contain several
        alternative ontology labels. The order in requirements will determine,
        which entity is used if several ontology labels can be found sweep. The
        first will be picked.
    conditions: NONE | DICT{STR: CALLABLE}, optional
        None or a dictionary of conditions that need to be satisfied by the
        entities which have been found.
        Default is None.
    conversions: NONE | DICT{STR: CALLABLE}, optional
        None or a dictionary of conversion functions, which will somehow change
        the found entity before returning their output.
        Default is None.
    args: LIST[STR], optional
        Optional arguments that can be passed to this function. They are assumed
        to be the keys for entities in sweep. This is used to determine which
        entity to use when several of them contain a required ontology label.
    kwargs: DICT{STR: ENTITY}, optional
        Keyword arguments which contain entities that will be assigned to sweep
        and the respective keys used for this assignement.
    """
    if kwargs:
        for key, value in kwargs.items():
            sweep[key] = value

    if args:
        if any([arg not in sweep for arg in args]):
            raise AttributeError(
                f"The key(s) {[arg for arg in args if arg not in sweep]} could "
                + f"not be found in the current {type(sweep).__name__} object."
            )
        else:
            arg_labels = [sweep[arg].ontology_label for arg in args]
            if len(set(arg_labels)) != len(arg_labels):
                raise AttributeError(
                    "Some entities specified with by the keys given as arguments "
                    + "have the same ontology_label. This is not allowed. "
                    + "Please resolve this ambiguity and try again."
                )

    for label in required_labels:
        if isinstance(label, str):
            label_key = sweep.get_entity_key(label)
            if label_key is None:
                raise AttributeError(
                    f"No entity with the ontology_label {label} could be found "
                    + f"in the current {type(sweep).__name__}-object. "
                    + "Please read the documentation, provide the appropriate "
                    + "enttities and try again."
                )
            elif isinstance(label_key, list) and not args:
                raise AttributeError(
                    f"Several entities with the ontology_label {label} were "
                    + f"found in the current {type(sweep).__name__}-object, "
                    + "but no keys were given as an argument to resolve this "
                    + "ambiguity. Please specify which entity with the "
                    + f"ontology_label {label} shall be used or make sure that "
                    + "only one of them is present and try again."
                )
            elif isinstance(label_key, list) and label not in arg_labels:
                raise AttributeError(
                    f"Several entities with the ontology_label {label} were "
                    + f"found in the current {type(sweep).__name__}-object, "
                    + "but none of the keys given as an argument was able to "
                    + "resolve this ambiguity. Please specify which entity with "
                    + f"the ontology_label {label} shall be used or make sure "
                    + "that only one of them is present and try again."
                )
