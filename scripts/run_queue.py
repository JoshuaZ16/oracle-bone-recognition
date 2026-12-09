from obc_lt.queue import main,event,status
if __name__=='__main__':
    try:
        main()
    except BaseException as e:
        status('failed',error=repr(e));event('queue_error',error=repr(e));raise
