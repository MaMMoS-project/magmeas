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
    sweep, required_labels, conditions=None, conversions=None, args=None, **kwargs
):
    """Prepare data used for a calculation.

    Parameters
    ----------
    sweep: SWEEP-like
        The Sweep-like object for which the needed entity is going to be
        extracted.
    required_labels: TUPLE[STR]
        A tuple of the ontology labels for which entities are looked up in sweep.
        The order in requirements will determine, which entity is used if several
        ontology labels can be found. The first will be picked.
    conditions: NONE | DICT{STR: CALLABLE}, optional
        None or a dictionary of conditions that need to be satisfied by the
        entities which have been found. Output of callable conditions is true
        when condition is fulfilled.
        Default is None.
    conversions: NONE | DICT{STR: CALLABLE}, optional
        None or a dictionary of conversion functions, which will somehow change
        the found entity before returning their output.
        Default is None.
    args: NONE | LIST[STR], optional
        Optional arguments that can be passed to this function. They are assumed
        to be the keys for entities in sweep. This is used to determine which
        entity to use when several of them contain a required ontology label.
        A key in args can also be used to pick the specific entity to choose if
        more than one entity with an ontology_label in required_labels are
        present in sweep. This can overwrite the order in required_labels.
    kwargs: DICT{STR: ENTITY}, optional
        Keyword arguments which contain entities that will be assigned to sweep
        and the respective keys used for this assignement.
    """
    if kwargs:
        for key, value in kwargs.items():
            if not isinstance(value, me.Entity):
                raise TypeError(
                    f"The value with the key {key} was not of the type "
                    + "mammos_entity.Entity, which is currently not allowed. "
                    + "Please only pass Entity objects as the value of "
                    + "keyword arguments and try again."
                )
            sweep[key] = value

    if args is not None:
        if any([arg not in sweep for arg in args]):
            raise AttributeError(
                f"The key(s) {[arg for arg in args if arg not in sweep]} could "
                + f"not be found in the current {type(sweep).__name__}-object. "
                + "Please only use keys that are present and try again."
            )
        else:
            arg_labels = {sweep[arg].ontology_label: arg for arg in args}
            if len(set(arg_labels)) != len(set(args)):
                raise AttributeError(
                    "Some entities specified by the keys given as arguments "
                    + "have the same ontology_label. This is not allowed. "
                    + "Please resolve this ambiguity and try again."
                )
    if all([sweep.get_entity_key(label) is None for label in required_labels]):
        raise AttributeError(
            "No entity which had any of the required ontology labels "
            + f"{required_labels} could be found in the current "
            + f"{type(sweep).__name__}-object. Please read the documentation, "
            + "provide the appropriate entities and try again."
        )

    output = None
    if args is not None:
        for k, v in arg_labels.items():
            if k in required_labels:
                output = sweep[v]
    if output is None:
        for label in required_labels:
            label_key = sweep.get_entity_key(label)
            if isinstance(label_key, list) and args is not None and label in arg_labels:
                output = sweep[arg_labels[label]]
                break
            elif isinstance(label_key, str):
                output = sweep[label_key]
                break

    if output is None:
        raise AttributeError(
            "Some of the required ontology labels could be found in the "
            + f"{type(sweep).__name__}-object, but but for all of them there "
            + "was more than one. None of those ambiguities "
            + "could be resolved with additional keys passed as arguments."
            + "Please make sure that only one entity contains any of the "
            + "required ontology labels or resolve this ambiguity by passing "
            + "keys specifying which entity to use as an argument and try again."
        )

    if (
        conditions is not None
        and output.ontology_label in conditions
        and not conditions[output.ontology_label](output)
    ):
        raise Exception(
            "The condition for entities with the ontology_label "
            + f"{output.ontology_label} was not fulfilled by the found entity: "
            + f"{output}\nPlease refer to the documentation, make sure that all "
            + "the necessary conditions are met and that the right entity was "
            + "found and try again."
        )

    if conversions is not None and output.ontology_label in conversions:
        output = conversions[output.ontology_label](output)

    return output
