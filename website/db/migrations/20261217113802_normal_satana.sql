CREATE TABLE `push_counts` (
	`id` text PRIMARY KEY NOT NULL,
	`hour` integer NOT NULL,
	`count` integer NOT NULL
);
--> statement-breakpoint
CREATE TABLE `push_ended` (
	`id` text PRIMARY KEY NOT NULL,
	`hour` integer NOT NULL
);
--> statement-breakpoint
CREATE INDEX `push_ended_hour` ON `push_ended` (`hour`);