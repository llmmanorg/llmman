import AsyncStorage from "@react-native-async-storage/async-storage";
import { act, fireEvent, render, renderHook, screen } from "@testing-library/react-native";
import { AppState, type AppStateStatus } from "react-native";

import Tasks from "@/app/(drawer)/tasks/index";
import { createTask, loadTasks, updateTasks } from "@/lib/tasks/store";
import { useTaskLifecycle } from "@/lib/tasks/useTaskLifecycle";

const mockAccess = jest.fn();
const mockRequest = jest.fn();
const mockSchedule = jest.fn(async (_task: { id: string }) => {});
jest.mock("@/lib/tasks/notify", () => ({
  notificationsAvailable: true,
  setupNotifications: async () => {},
  onNotificationTap: () => () => {},
  cancelTaskNotification: async () => {},
  notificationAccess: () => mockAccess(),
  requestNotificationAccess: () => mockRequest(),
  scheduleTaskNotification: (task: { id: string }) => mockSchedule(task),
}));
jest.mock("@/lib/tasks/background", () => ({
  backgroundAvailable: true,
  syncBackgroundTask: async () => {},
}));
jest.mock("@/lib/tasks/runner", () => ({ runDueTasks: async () => {}, isRunning: () => false }));
jest.mock("expo-router", () => ({ router: { push: jest.fn() } }));
jest.mock("@/lib/ModelsContext", () => ({ useModels: () => ({ displayName: (ref: string) => ref }) }));
jest.mock("@/lib/ServersContext", () => ({ useServers: () => ({ servers: [], active: null }) }));

const task = (id: string) =>
  createTask(
    {
      title: id,
      prompt: "p",
      model: "m",
      server: "http://10.0.0.5:17434",
      schedule: { kind: "daily", time: "08:00" },
      enabled: true,
    },
    Date.now(),
    id,
  );

let listeners: Set<(state: AppStateStatus) => void>;
const comeBack = () => act(async () => listeners.forEach((listener) => listener("active")));
const scheduled = () => mockSchedule.mock.calls.map(([t]) => t.id).sort();

beforeEach(async () => {
  listeners = new Set();
  jest.spyOn(AppState, "addEventListener").mockImplementation((_type, listener) => {
    listeners.add(listener);
    return { remove: () => listeners.delete(listener) } as ReturnType<typeof AppState.addEventListener>;
  });
  await AsyncStorage.clear();
  await loadTasks();
  await updateTasks(() => [task("one"), task("two")]);
  mockAccess.mockReset().mockResolvedValue("denied");
  mockRequest.mockReset();
  mockSchedule.mockClear();
});
afterEach(() => jest.restoreAllMocks());

test("the notice goes once notifications were allowed in Settings", async () => {
  await render(<Tasks />);
  await comeBack();
  expect(screen.getByText("Notifications are off")).toBeTruthy();
  mockAccess.mockResolvedValue("granted");
  await comeBack();
  expect(screen.queryByText("Notifications are off")).toBeNull();
});

test("allowing notifications on the page schedules every task", async () => {
  mockAccess.mockResolvedValue("undetermined");
  mockRequest.mockResolvedValue("granted");
  await render(<Tasks />);
  await fireEvent.press(screen.getByRole("button", { name: "Allow notifications" }));
  expect(scheduled()).toEqual(["one", "two"]);
  expect(screen.queryByText("Notifications are off")).toBeNull();
});

test("the app schedules every task when it returns with the permission newly granted, and only then", async () => {
  await renderHook(() => useTaskLifecycle(true));
  await act(async () => {});
  mockSchedule.mockClear();

  await comeBack();
  expect(scheduled()).toEqual([]);

  mockAccess.mockResolvedValue("granted");
  await comeBack();
  expect(scheduled()).toEqual(["one", "two"]);

  await comeBack();
  expect(scheduled()).toEqual(["one", "two"]);
});

test("a check that starts before the first one answered still sees the permission change", async () => {
  const answers: ((access: string) => void)[] = [];
  mockAccess.mockImplementation(() => new Promise((resolve) => answers.push(resolve)));
  await renderHook(() => useTaskLifecycle(true));
  await comeBack();
  mockSchedule.mockClear();

  await act(async () => answers[0]?.("denied"));
  expect(scheduled()).toEqual([]);
  await act(async () => answers[1]?.("granted"));
  expect(scheduled()).toEqual(["one", "two"]);
});
