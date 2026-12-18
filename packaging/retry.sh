#!/usr/bin/env bash
# Retries one command that talks to an outside service (a pull, a disk image
# attach) with a growing wait. Do not wrap a whole build or test run in it.
#
#   packaging/retry.sh [-n ATTEMPTS] [-d FIRST_DELAY] [-m MAX_DELAY] -- <command> [args...]
#
# or sourced (`. packaging/retry.sh`), where `retry` takes the same words and
# <command> may be a shell function. Defaults: 5 attempts, 5 s doubling up to
# 60 s. The last failure is returned with its own status and output.

retry() {
	local attempts=5 delay=5 max=60 opt status attempt
	OPTIND=1
	while getopts 'n:d:m:' opt; do
		case "$opt" in
		n) attempts=$OPTARG ;;
		d) delay=$OPTARG ;;
		m) max=$OPTARG ;;
		*) return 2 ;;
		esac
	done
	shift $((OPTIND - 1))
	[ "${1:-}" = -- ] && shift
	if [ $# -eq 0 ]; then
		echo "usage: retry [-n ATTEMPTS] [-d FIRST_DELAY] [-m MAX_DELAY] -- <command> [args...]" >&2
		return 2
	fi
	case "$attempts$delay$max" in
	*[!0-9]* | '')
		echo "retry: -n, -d and -m take whole numbers" >&2
		return 2
		;;
	esac

	attempt=1
	while :; do
		status=0
		"$@" || status=$?
		[ "$status" -ne 0 ] || return 0
		if [ "$attempt" -ge "$attempts" ]; then
			echo "::error::\`$*\` failed with status $status after $attempt attempts" >&2
			return "$status"
		fi
		echo "::warning::\`$*\` failed with status $status (attempt $attempt/$attempts); retrying in $delay s" >&2
		sleep "$delay"
		attempt=$((attempt + 1))
		delay=$((delay * 2 > max ? max : delay * 2))
	done
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
	set -euo pipefail
	retry "$@"
fi
