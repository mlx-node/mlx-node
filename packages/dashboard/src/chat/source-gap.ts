/**
 * Why the agents of a mode cannot read an account of the user. `off`: its switch. `unknown`: the switch is on, and the
 * app could not see yet whether it can read: a check that failed, a keychain that does not answer. It can come by
 * itself, so nothing may tell the user that it is off. `no-access`: only the user can change that.
 */
export type SourceGap = 'off' | 'unknown' | 'no-access';
